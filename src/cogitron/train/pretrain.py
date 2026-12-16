"""Pretraining loop — book Ch. 5 + HF-course style logging/checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cogitron.config import save_config
from cogitron.data.dataset import build_causal_dataset, collate_batch
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.errors import StopRequested
from cogitron.model.gpt import GPTModel
from cogitron.utils import count_parameters, get_lr, resolve_device, resolve_dtype, set_seed


def _calc_loss_batch(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    model: GPTModel,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    logits = model(input_ids)
    return F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction=reduction
    )


def _validate_plateau_settings(*, early_patience: int, plateau_patience: int, factor: float, min_scale: float, min_delta: float) -> None:
    if early_patience < 0 or plateau_patience < 0:
        raise ValueError("patience cannot be negative")
    if not all(math.isfinite(float(value)) for value in (factor, min_scale, min_delta)):
        raise ValueError("plateau settings must be finite")
    if min_delta < 0:
        raise ValueError("min_delta cannot be negative")
    if not 0.0 < factor < 1.0 or not 0.0 < min_scale <= 1.0:
        raise ValueError("plateau_factor must be in (0, 1) and plateau_min_lr_scale in (0, 1]")


def _validate_training_settings(grad_accum: int, max_grad_norm: float) -> None:
    if grad_accum < 1:
        raise ValueError("train.grad_accum_steps must be at least 1")
    if not torch.isfinite(torch.tensor(float(max_grad_norm))) or max_grad_norm <= 0:
        raise ValueError("train.max_grad_norm must be a finite value greater than 0")


def _validate_loop_intervals(*, eval_every: int, save_every: int, log_every: int) -> None:
    """Reject zero/negative modulo intervals before entering the training loop."""
    for name, value in (
        ("eval_every", eval_every),
        ("save_every", save_every),
        ("log_every", log_every),
    ):
        if value < 1:
            raise ValueError(f"train.{name} must be at least 1")


def _rescale_partial_gradients(model: GPTModel, grad_accum: int, microbatches: int) -> None:
    """Correctly average a final, incomplete gradient-accumulation window."""
    if microbatches <= 0 or microbatches >= grad_accum:
        return
    scale = grad_accum / microbatches
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(scale)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore available RNG streams; older/partial checkpoints must not block resume."""
    if not isinstance(state, dict):
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
    except (KeyError, TypeError, ValueError, RuntimeError):
        return
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except (TypeError, ValueError, RuntimeError):
            pass


def _autocast_context(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Replace a checkpoint only after its complete temporary file is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(content, encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _dataloader_options(data_cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Build safe DataLoader performance options for CPU and accelerator runs."""
    workers = int(data_cfg.get("num_workers", 0))
    if workers < 0:
        raise ValueError("data.num_workers cannot be negative")
    options: dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(data_cfg.get("pin_memory", device.type == "cuda")),
    }
    if workers > 0:
        options["persistent_workers"] = bool(data_cfg.get("persistent_workers", True))
        prefetch = int(data_cfg.get("prefetch_factor", 2))
        if prefetch < 1:
            raise ValueError("data.prefetch_factor must be at least 1")
        options["prefetch_factor"] = prefetch
    return options


@torch.no_grad()
def evaluate(
    model: GPTModel, loader: DataLoader, device: torch.device, max_batches: int = 50,
    dtype: torch.dtype = torch.float32,
) -> float:
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    try:
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)
            # Sum token losses and divide once at the end. Averaging batch means
            # would overweight a smaller final batch or batches with more padding.
            with _autocast_context(device, dtype):
                loss_sum = _calc_loss_batch(x, y, model, reduction="sum")
            total_loss += float(loss_sum.item())
            total_tokens += int((y != -100).sum().item())
        if total_tokens == 0:
            raise RuntimeError("Evaluation loader produced no valid target tokens")
        return total_loss / total_tokens
    finally:
        model.train(was_training)


def _validate_checkpoint_payload(ckpt: Any, path: str | Path) -> dict[str, Any]:
    """Validate the minimum native checkpoint contract before restoring state."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint at {path}: expected a mapping")
    if not isinstance(ckpt.get("model_cfg"), dict):
        raise ValueError(f"Invalid checkpoint at {path}: missing or invalid model_cfg")
    if not isinstance(ckpt.get("model_state"), dict):
        raise ValueError(f"Invalid checkpoint at {path}: missing or invalid model_state")
    raw_step = ckpt.get("step", 0)
    if raw_step is None:
        raw_step = 0
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
        raise ValueError(f"Invalid checkpoint at {path}: step must be a non-negative integer")
    ckpt["step"] = raw_step
    return ckpt


def save_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: dict[str, Any],
    extra: dict[str, Any] | None = None,
    *,
    scaler: Any | None = None,
    scheduler_state: dict[str, Any] | None = None,
) -> None:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step must be a non-negative integer")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "model_cfg": model.cfg,
        "extra": extra or {},
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "scheduler_state": scheduler_state or {},
        "rng_state": _capture_rng_state(),
    }
    _atomic_torch_save(payload, path)
    save_config(cfg, path.with_suffix(".yaml"))
    # Cheap sidecar so the dashboard can show the *actual* checkpoint shape
    # without loading the full state dict on every status poll.
    meta = {
        "step": int(step),
        "model_cfg": dict(model.cfg),
        "params": (extra or {}).get("params"),
        "saved": time.time(),
    }
    _atomic_write_text(path.with_suffix(".json"), json.dumps(meta, indent=2))


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[GPTModel, torch.optim.Optimizer | None, int, dict[str, Any]]:
    ckpt = _validate_checkpoint_payload(
        torch.load(path, map_location=device, weights_only=False), path
    )
    model = GPTModel(ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, None, int(ckpt.get("step", 0)), ckpt


def effective_resume(train_cfg: dict[str, Any]) -> str | None:
    """Explicit resume path, or the newest checkpoint in the output dir.

    A bare `train` / dashboard ignite should extend the existing checkpoint
    instead of overwriting it from scratch, so an unset `train.resume` falls
    back to `<output_dir>/latest.pt` when it exists.
    """
    resume = train_cfg.get("resume")
    if resume:
        return str(resume)
    candidate = Path(train_cfg.get("output_dir", "checkpoints/pretrain")) / "latest.pt"
    return str(candidate) if candidate.exists() else None


def checkpoint_step(path: str | Path | None) -> int:
    """Read the training step from a checkpoint without keeping tensors in memory."""
    if not path:
        return 0
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return 0
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    except Exception as exc:  # noqa: BLE001 - do not silently restart from a corrupt checkpoint
        raise ValueError(f"Cannot read checkpoint step from {checkpoint_path}") from exc
    try:
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid checkpoint payload at {checkpoint_path}: expected a mapping")
        step = ckpt.get("step", 0)
        if step is None:
            step = 0
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(
                f"Invalid training step in checkpoint {checkpoint_path}: expected a non-negative integer"
            )
        return step
    finally:
        del ckpt


def _arch_signature(model_cfg: dict[str, Any]) -> tuple[int, int, int, int, bool]:
    """State-dict-shape-relevant fields (drop_rate/n_heads do not change shapes)."""
    return (
        int(model_cfg.get("emb_dim", 0)),
        int(model_cfg.get("context_length", 0)),
        int(model_cfg.get("n_layers", 0)),
        int(model_cfg.get("vocab_size", 0)),
        bool(model_cfg.get("qkv_bias", False)),
    )


def pretrain(
    cfg: dict[str, Any],
    *,
    rsi_buffer: list[str] | None = None,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    train_cfg = cfg["train"]
    model_cfg = dict(cfg["model"])
    data_cfg = cfg["data"]

    set_seed(int(train_cfg.get("seed", 42)))
    device = resolve_device(str(train_cfg.get("device", "auto")))
    dtype = resolve_dtype(str(train_cfg.get("dtype", "float32")), device)

    processed = Path(data_cfg.get("processed_dir", "data/processed"))
    tok_path = processed / "tokenizer"
    if not tok_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tok_path}. Run: cogitron ingest ... first."
        )
    tokenizer = CogitronTokenizer.load(tok_path)
    model_cfg["vocab_size"] = tokenizer.vocab_size

    train_path = data_cfg.get("train_path") or str(processed / "train")
    val_path = data_cfg.get("val_path") or str(processed / "val")
    text_col = data_cfg.get("text_column", "text")
    context = int(model_cfg["context_length"])

    train_ds = build_causal_dataset(train_path, tokenizer, context, text_column=text_col)
    val_ds = build_causal_dataset(val_path, tokenizer, context, text_column=text_col)

    if rsi_buffer:
        from cogitron.data.dataset import CausalLMDataset

        mix_ratio = float(cfg.get("rsi", {}).get("mix_ratio", 0.2))
        rsi_ds = CausalLMDataset(rsi_buffer, tokenizer, max_length=context, stride=context)
        # simple concatenate with mix: oversample RSI by ratio
        if len(rsi_ds) > 0 and mix_ratio > 0:
            n_extra = max(1, int(len(train_ds) * mix_ratio))
            # repeat RSI windows to approximate mix_ratio
            reps = max(1, n_extra // max(len(rsi_ds), 1))
            train_ds.input_ids = list(train_ds.input_ids) + list(rsi_ds.input_ids) * reps
            train_ds.target_ids = list(train_ds.target_ids) + list(rsi_ds.target_ids) * reps

    batch_size = int(train_cfg["batch_size"])
    loader_options = _dataloader_options(data_cfg, device)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        drop_last=True,
        **loader_options,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        drop_last=False,
        **loader_options,
    )

    if not len(train_loader):
        raise RuntimeError("Train loader is empty — ingest more data or lower context_length/batch_size.")

    model = GPTModel.from_config(model_cfg).to(device=device)
    params = count_parameters(model)
    if log:
        log(
            f"model {model_cfg['n_layers']}L · emb {model_cfg['emb_dim']} · "
            f"heads {model_cfg['n_heads']} · ctx {model_cfg['context_length']} · "
            f"{params['total']:,} params · {device}"
        )

    betas = train_cfg.get("betas", [0.9, 0.95])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
        betas=(float(betas[0]), float(betas[1])),
    )
    precision_name = str(train_cfg.get("dtype", "float32")).lower()
    if precision_name in {"fp16", "float16", "bf16", "bfloat16"} and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device; use float32 on CPU/MPS")
    if precision_name in {"bf16", "bfloat16"} and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported by this CUDA device")
    amp_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    scaler_enabled = amp_enabled and dtype == torch.float16
    # torch.cuda.amp.GradScaler is deprecated on recent PyTorch releases.
    # Keep compatibility with the project's PyTorch >=2.1 floor.
    amp_namespace = getattr(torch, "amp", None)
    modern_scaler = getattr(amp_namespace, "GradScaler", None) if amp_namespace else None
    if modern_scaler is not None:
        scaler = modern_scaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    out_dir = Path(train_cfg.get("output_dir", "checkpoints/pretrain"))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    start_step = 0
    plateau_state = {"best_loss": float("inf"), "bad_evals": 0, "lr_scale": 1.0, "stop_evals": 0}
    resume = effective_resume(train_cfg)
    if resume and log and not train_cfg.get("resume"):
        log(f"auto-resuming from {resume}")
    if resume:
        try:
            ckpt = _validate_checkpoint_payload(
                torch.load(resume, map_location="cpu", weights_only=False), resume
            )
            state = ckpt.get("model_state")
            ckpt_cfg = dict(ckpt.get("model_cfg") or {})
            grew_on_resume = False
            if (
                state is not None
                and ckpt_cfg
                and _arch_signature(ckpt_cfg) != _arch_signature(model_cfg)
            ):
                # The config now asks for a bigger architecture: transplant the
                # checkpoint into it instead of throwing the learned weights away.
                from cogitron.train.grow import grow_state_dict

                try:
                    state = grow_state_dict(
                        state, ckpt_cfg, model_cfg, seed=int(train_cfg.get("seed", 42))
                    )
                    grew_on_resume = True
                    if log:
                        log(
                            "resume: transplanted checkpoint "
                            f"{ckpt_cfg.get('n_layers')}L/{ckpt_cfg.get('emb_dim')}d -> "
                            f"{model_cfg['n_layers']}L/{model_cfg['emb_dim']}d"
                        )
                except Exception as exc:  # noqa: BLE001 - fall back to fresh init
                    if log:
                        log(f"resume skipped (incompatible architecture): {exc}")
                    state = None

            if state is None:
                if log:
                    log("resume skipped · training from a fresh initialisation")
            else:
                try:
                    model.load_state_dict(state)
                except RuntimeError as exc:
                    # Usually a vocabulary/architecture change after ingesting new data.
                    if log:
                        log(f"resume skipped (weights incompatible): {exc}")
                else:
                    if "optimizer_state" in ckpt and not grew_on_resume:
                        try:
                            optimizer.load_state_dict(ckpt["optimizer_state"])
                        except (ValueError, RuntimeError):
                            pass
                    start_step = int(ckpt.get("step", 0))
                    # LR scheduling is stateless: the checkpointed cursor plus the
                    # current schedule config reconstructs its exact next LR.
                    scheduler_state = ckpt.get("scheduler_state") or {}
                    plateau_state.update(scheduler_state.get("plateau", {}))
                    if scheduler_state and int(scheduler_state.get("step", start_step)) != start_step and log:
                        log("resume: scheduler cursor differs from checkpoint step; using checkpoint step")
                    if ckpt.get("scaler_state") and scaler.is_enabled():
                        try:
                            scaler.load_state_dict(ckpt["scaler_state"])
                        except (ValueError, RuntimeError, KeyError):
                            if log:
                                log("resume: ignored incompatible gradient-scaler state")
                    _restore_rng_state(ckpt.get("rng_state"))
        except FileNotFoundError:
            if log:
                log(f"resume checkpoint not found: {resume}")

    max_steps = int(train_cfg["max_steps"])
    if start_step >= max_steps and log:
        log(
            f"resume at step {start_step} >= max_steps {max_steps} · nothing to train; "
            "raise max_steps (dashboard budgets are relative)"
        )
    warmup = int(train_cfg.get("warmup_steps", 0))
    peak_lr = float(train_cfg["learning_rate"])
    lr_schedule = str(train_cfg.get("lr_schedule", "cosine")).lower()
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    # Validate scheduler options before entering the training loop.
    get_lr(0, max_steps=int(train_cfg["max_steps"]), warmup_steps=warmup,
           lr=peak_lr, schedule=lr_schedule, min_lr_ratio=min_lr_ratio)
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    _validate_training_settings(grad_accum, max_grad_norm)
    eval_every = int(train_cfg.get("eval_every", 200))
    save_every = int(train_cfg.get("save_every", 500))
    log_every = int(train_cfg.get("log_every", 20))
    _validate_loop_intervals(eval_every=eval_every, save_every=save_every, log_every=log_every)
    keep_last = int(train_cfg.get("keep_last_checkpoints", 2))
    early_patience = int(train_cfg.get("early_stopping_patience", 0))
    plateau_patience = int(train_cfg.get("plateau_patience", 0))
    plateau_factor = float(train_cfg.get("plateau_factor", 0.5))
    plateau_min_scale = float(train_cfg.get("plateau_min_lr_scale", 0.1))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    _validate_plateau_settings(early_patience=early_patience, plateau_patience=plateau_patience,
                               factor=plateau_factor, min_scale=plateau_min_scale, min_delta=min_delta)

    def _prune_checkpoints() -> None:
        """Keep disk usage bounded across long autonomous runs."""
        if keep_last <= 0:
            return
        numbered = []
        for path in out_dir.glob("step_*.pt"):
            try:
                numbered.append((int(path.stem.split("_", 1)[1]), path))
            except (IndexError, ValueError):
                continue
        for _, stale in sorted(numbered)[:-keep_last]:
            stale.unlink(missing_ok=True)

    model.train()
    step = start_step
    tokens = 0
    t0 = time.time()
    train_iter = iter(train_loader)
    pbar = tqdm(total=max_steps, initial=start_step, desc="pretrain", disable=None)

    optimizer.zero_grad(set_to_none=True)
    accumulation_count = 0
    recent_losses: list[float] = []
    last_grad_norm = 0.0
    while step < max_steps:
        if should_stop is not None and should_stop():
            pbar.close()
            raise StopRequested()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = get_lr(
            step, max_steps=max_steps, warmup_steps=warmup, lr=peak_lr,
            schedule=lr_schedule, min_lr_ratio=min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(plateau_state["lr_scale"])

        non_blocking = bool(loader_options.get("pin_memory", False))
        x = batch["input_ids"].to(device, non_blocking=non_blocking)
        y = batch["labels"].to(device, non_blocking=non_blocking)
        with _autocast_context(device, dtype):
            loss = _calc_loss_batch(x, y, model) / grad_accum
        scaler.scale(loss).backward()
        recent_losses.append(float(loss.detach().item()) * grad_accum)
        if len(recent_losses) > log_every:
            recent_losses.pop(0)
        accumulation_count += 1
        tokens += int((y != -100).sum().item())

        if accumulation_count == grad_accum:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            last_grad_norm = float(grad_norm.detach().item())
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accumulation_count = 0

        step += 1
        pbar.update(1)

        # Flush an incomplete final window before evaluation/checkpointing so
        # latest.pt always contains the weights corresponding to the final step.
        if step == max_steps and accumulation_count:
            _rescale_partial_gradients(model, grad_accum, accumulation_count)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            last_grad_norm = float(grad_norm.detach().item())
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accumulation_count = 0

        # Never checkpoint with uncommitted gradients: optimizer state alone
        # cannot represent a partially accumulated update.
        if step % save_every == 0 and accumulation_count:
            _rescale_partial_gradients(model, grad_accum, accumulation_count)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            last_grad_norm = float(grad_norm.detach().item())
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accumulation_count = 0

        if step % log_every == 0:
            pbar.set_postfix(
                loss=f"{sum(recent_losses) / max(len(recent_losses), 1):.4f}",
                lr=f"{lr:.2e}", grad=f"{last_grad_norm:.3f}",
            )

        should_early_stop = False
        if step % eval_every == 0 or step == max_steps:
            val_loss = evaluate(model, val_loader, device, dtype=dtype)
            metrics = {
                "step": step,
                "train_loss": sum(recent_losses) / max(len(recent_losses), 1),
                "val_loss": val_loss,
                "lr": lr,
                "grad_norm": last_grad_norm,
                "precision": precision_name,
                "tokens": tokens,
                "tokens_per_sec": tokens / max(time.time() - t0, 1e-9),
                "elapsed_sec": time.time() - t0,
                "params": params,
            }
            with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")
            improved = val_loss < float(plateau_state["best_loss"]) - min_delta
            if improved:
                plateau_state.update(best_loss=val_loss, bad_evals=0, stop_evals=0)
                save_checkpoint(out_dir / "best.pt", model, optimizer, step, cfg,
                                extra={"params": params, "best_val_loss": val_loss},
                                scaler=scaler, scheduler_state={"step": step, "plateau": dict(plateau_state)})
            else:
                plateau_state["bad_evals"] += 1
                plateau_state["stop_evals"] += 1
                if plateau_patience and plateau_state["bad_evals"] >= plateau_patience:
                    plateau_state["lr_scale"] = max(plateau_min_scale, plateau_state["lr_scale"] * plateau_factor)
                    plateau_state["bad_evals"] = 0
                    if log:
                        log(f"validation plateau · reducing LR scale to {plateau_state['lr_scale']:.3f}")
            should_early_stop = bool(early_patience and plateau_state["stop_evals"] >= early_patience)
            if log:
                log(
                    f"step {step}/{max_steps} · train {metrics['train_loss']:.4f} · "
                    f"val {val_loss:.4f} · lr {lr * plateau_state['lr_scale']:.2e}"
                )

        if step % save_every == 0 or step == max_steps or should_early_stop:
            ckpt_path = out_dir / f"step_{step}.pt"
            scheduler_state = {
                "step": step, "schedule": lr_schedule, "warmup_steps": warmup,
                "max_steps": max_steps, "peak_lr": peak_lr, "min_lr_ratio": min_lr_ratio,
                "plateau": dict(plateau_state),
            }
            save_checkpoint(
                ckpt_path, model, optimizer, step, cfg, extra={"params": params},
                scaler=scaler, scheduler_state=scheduler_state,
            )
            save_checkpoint(
                out_dir / "latest.pt", model, optimizer, step, cfg, extra={"params": params},
                scaler=scaler, scheduler_state=scheduler_state,
            )
            _prune_checkpoints()
            if log:
                log(f"saved checkpoint -> {ckpt_path.relative_to(Path.cwd()) if ckpt_path.is_relative_to(Path.cwd()) else ckpt_path}")
        if should_early_stop:
            if log:
                log(f"early stopping · validation did not improve for {early_patience} evaluations")
            break

    pbar.close()
    if log:
        log(f"pretrain complete · {step} steps · {tokens:,} tokens")
    return {
        "output_dir": str(out_dir),
        "steps": step,
        "params": params,
        "latest": str(out_dir / "latest.pt"),
    }
