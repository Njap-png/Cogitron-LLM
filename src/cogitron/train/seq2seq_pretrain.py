"""Standalone encoder-decoder span-corruption pretraining loop.

The legacy GPT pretraining implementation remains untouched. This loop is
intended as a small, auditable reference path before accelerator-scale runs.
"""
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

from cogitron.data.span_corruption import (
    SpanCorruptionCollator,
    build_span_corruption_dataset,
)
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _autocast(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled)


def _make_collator(cfg: dict[str, Any], tokenizer: CogitronTokenizer, seed: int):
    data_cfg = cfg.get("data", {})
    model_cfg = cfg["model"]
    sentinels = data_cfg.get("sentinel_token_ids")
    if not isinstance(sentinels, list) or not sentinels:
        raise ValueError(
            "span corruption requires data.sentinel_tokens (strings) or "
            "data.sentinel_token_ids (pre-registered IDs)"
        )
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("tokenizer must define eos_token_id")
    pad_id = int(data_cfg.get("pad_token_id", tokenizer.pad_token_id)) if data_cfg.get("pad_token_id", tokenizer.pad_token_id) is not None else -1
    if pad_id < 0 or pad_id == int(eos_id):
        raise ValueError("tokenizer must define a PAD token distinct from EOS")
    start_id = int(data_cfg.get("decoder_start_token_id", pad_id))
    return SpanCorruptionCollator(
        sentinel_token_ids=sentinels,
        eos_token_id=int(eos_id),
        pad_token_id=pad_id,
        decoder_start_token_id=start_id,
        noise_density=float(data_cfg.get("noise_density", 0.15)),
        mean_noise_span_length=float(data_cfg.get("mean_noise_span_length", 3.0)),
        max_source_length=int(model_cfg["max_source_length"]),
        max_target_length=int(model_cfg["max_target_length"]),
        vocab_size=tokenizer.vocab_size,
        generator=torch.Generator().manual_seed(seed),
    )


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device):
    return {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}


@torch.no_grad()
def evaluate_seq2seq(
    model: CogitronSeq2Seq,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_batches: int = 50,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    loss_sum = aux_sum = 0.0
    token_count = correct_tokens = 0
    try:
        for index, raw_batch in enumerate(loader):
            if index >= max_batches:
                break
            batch = _move_batch(raw_batch, device)
            with _autocast(device, dtype):
                result = model(
                    batch["input_ids"],
                    batch["decoder_input_ids"],
                    attention_mask=batch["attention_mask"],
                    decoder_attention_mask=batch["decoder_attention_mask"],
                )
                logits = result["logits"]
                loss = F.cross_entropy(
                    logits.flatten(0, 1), batch["labels"].flatten(),
                    ignore_index=-100, reduction="sum",
                )
            loss_sum += float(loss.item())
            aux_sum += float(result["aux_loss"].float().item())
            valid_labels = batch["labels"] != -100
            token_count += int(valid_labels.sum().item())
            correct_tokens += int((logits.argmax(dim=-1)[valid_labels] == batch["labels"][valid_labels]).sum().item())
        if token_count == 0:
            raise RuntimeError("validation loader produced no target tokens")
        return {"loss": loss_sum / token_count, "token_accuracy": correct_tokens / token_count, "aux_loss": aux_sum / max(1, min(len(loader), max_batches))}
    finally:
        model.train(was_training)


def _filter_sampling_logits(
    logits: torch.Tensor,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    filtered = logits.clone()
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        threshold = torch.topk(filtered, min(top_k, filtered.size(-1)), dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
    return filtered


def _beam_search_one(
    model: CogitronSeq2Seq,
    memory: torch.Tensor,
    encoder_mask: torch.Tensor | None,
    *,
    decoder_start_token_id: int,
    eos_token_id: int,
    pad_token_id: int | None,
    max_new_tokens: int,
    num_beams: int,
    length_penalty: float,
) -> list[int]:
    beams: list[tuple[list[int], float, bool]] = [([decoder_start_token_id], 0.0, False)]
    for _ in range(max_new_tokens):
        candidates: list[tuple[list[int], float, bool]] = []
        for sequence, score, finished in beams:
            if finished:
                candidates.append((sequence, score, True))
                continue
            decoder_ids = torch.tensor([sequence], dtype=torch.long, device=memory.device)
            decoder_mask = torch.ones_like(decoder_ids, dtype=torch.bool)
            logits, _ = model.decode(
                decoder_ids,
                memory,
                encoder_attention_mask=encoder_mask,
                decoder_attention_mask=decoder_mask,
            )
            next_logits = logits[0, -1].float()
            if pad_token_id is not None:
                next_logits[pad_token_id] = float("-inf")
            log_probs = torch.log_softmax(next_logits, dim=-1)
            values, indices = torch.topk(log_probs, k=min(num_beams, log_probs.numel()))
            for value, token in zip(values.tolist(), indices.tolist()):
                next_sequence = [*sequence, int(token)]
                candidates.append((next_sequence, score + float(value), token == eos_token_id))
        def rank(item: tuple[list[int], float, bool]) -> float:
            generated_length = max(1, len(item[0]) - 1)
            return item[1] / (((5.0 + generated_length) / 6.0) ** length_penalty)
        beams = sorted(candidates, key=rank, reverse=True)[:num_beams]
        if all(item[2] for item in beams):
            break
    best = max(
        beams,
        key=lambda item: item[1] / (((5.0 + max(1, len(item[0]) - 1)) / 6.0) ** length_penalty),
    )
    return best[0]


@torch.no_grad()
def generate_seq2seq(
    model: CogitronSeq2Seq,
    input_ids: torch.Tensor,
    *,
    decoder_start_token_id: int,
    eos_token_id: int,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 64,
    strategy: str = "greedy",
    pad_token_id: int | None = None,
    num_beams: int = 4,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    length_penalty: float = 1.0,
) -> torch.Tensor:
    """Generate with greedy decoding, beam search, or temperature/top-k/top-p sampling."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    strategy = strategy.lower().replace("-", "_")
    if strategy not in {"greedy", "beam", "beam_search", "sampling", "sample"}:
        raise ValueError("strategy must be greedy, beam, or sampling")
    if strategy in {"beam", "beam_search"} and num_beams < 2:
        raise ValueError("num_beams must be at least 2 for beam search")
    if strategy in {"sampling", "sample"} and temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if pad_token_id is not None and pad_token_id == eos_token_id:
        raise ValueError("pad_token_id must be distinct from eos_token_id")
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, source_length]")

    was_training = model.training
    model.eval()
    try:
        memory, _ = model.encode(input_ids, attention_mask)
        limit = min(max_new_tokens, model.max_target_length - 1)
        if strategy in {"beam", "beam_search"}:
            outputs = []
            for index in range(input_ids.size(0)):
                one_mask = attention_mask[index:index + 1] if attention_mask is not None else None
                sequence = _beam_search_one(
                    model,
                    memory[index:index + 1],
                    one_mask,
                    decoder_start_token_id=int(decoder_start_token_id),
                    eos_token_id=int(eos_token_id),
                    pad_token_id=pad_token_id,
                    max_new_tokens=limit,
                    num_beams=int(num_beams),
                    length_penalty=float(length_penalty),
                )
                outputs.append(sequence)
            width = max(len(sequence) for sequence in outputs)
            result = torch.full(
                (len(outputs), width), int(eos_token_id), dtype=torch.long, device=input_ids.device
            )
            for index, sequence in enumerate(outputs):
                result[index, :len(sequence)] = torch.tensor(sequence, device=input_ids.device)
            return result

        generated = torch.full(
            (input_ids.size(0), 1), int(decoder_start_token_id),
            dtype=torch.long, device=input_ids.device,
        )
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        for _ in range(limit):
            decoder_mask = torch.ones_like(generated, dtype=torch.bool)
            logits, _ = model.decode(
                generated,
                memory,
                encoder_attention_mask=attention_mask,
                decoder_attention_mask=decoder_mask,
            )
            next_logits = logits[:, -1].float()
            if pad_token_id is not None:
                next_logits[:, pad_token_id] = float("-inf")
            if strategy in {"sampling", "sample"}:
                next_logits = _filter_sampling_logits(
                    next_logits / float(temperature), top_k=top_k, top_p=top_p
                )
                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
            else:
                next_token = next_logits.argmax(dim=-1)
            next_token = torch.where(
                finished, torch.full_like(next_token, int(eos_token_id)), next_token
            )
            generated = torch.cat((generated, next_token[:, None]), dim=1)
            finished |= next_token.eq(int(eos_token_id))
            if bool(finished.all()):
                break
        return generated
    finally:
        model.train(was_training)


def pretrain_seq2seq(
    cfg: dict[str, Any],
    *,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train CogitronSeq2Seq using T5-style span corruption."""
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    model_cfg = dict(cfg["model"])
    seed = int(train_cfg.get("seed", 42))
    _seed_everything(seed)

    device_name = str(train_cfg.get("device", "auto")).lower()
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    precision = str(train_cfg.get("dtype", "float32")).lower()
    dtype_map = {
        "float32": torch.float32, "fp32": torch.float32,
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    }
    if precision not in dtype_map:
        raise ValueError(f"unsupported train.dtype: {precision}")
    dtype = dtype_map[precision]
    if dtype != torch.float32 and device.type != "cuda":
        raise ValueError("mixed precision requires CUDA; use float32 on CPU")
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported by this CUDA device")

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    tokenizer_path = Path(data_cfg.get("tokenizer_path", processed_dir / "tokenizer"))
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_path}")
    tokenizer = CogitronTokenizer.load(tokenizer_path)
    pad_token_id = tokenizer.ensure_pad_token(str(data_cfg.get("pad_token", "<|pad|>")))
    data_cfg["pad_token_id"] = pad_token_id
    data_cfg["decoder_start_token_id"] = int(data_cfg.get("decoder_start_token_id", pad_token_id))
    sentinel_tokens = data_cfg.get("sentinel_tokens")
    if sentinel_tokens:
        data_cfg["sentinel_token_ids"] = tokenizer.add_special_tokens(sentinel_tokens)
    elif not data_cfg.get("sentinel_token_ids"):
        raise ValueError("configure data.sentinel_tokens or data.sentinel_token_ids")
    model_cfg["vocab_size"] = tokenizer.vocab_size

    train_path = str(data_cfg.get("train_path", processed_dir / "train"))
    val_path = str(data_cfg.get("val_path", processed_dir / "val"))
    text_column = str(data_cfg.get("text_column", "text"))
    chunk_length = int(data_cfg.get("chunk_length", model_cfg["max_source_length"]))
    train_data = build_span_corruption_dataset(
        train_path, tokenizer, text_column=text_column, chunk_length=chunk_length
    )
    val_data = build_span_corruption_dataset(
        val_path, tokenizer, text_column=text_column, chunk_length=chunk_length
    )

    train_collator = _make_collator(cfg, tokenizer, seed + 1)
    # Fixed validation corruption stream makes comparisons less noisy/repeatable.
    val_collator = _make_collator(cfg, tokenizer, seed + 2)
    workers = int(data_cfg.get("num_workers", 0))
    if workers < 0:
        raise ValueError("data.num_workers cannot be negative")
    loader_options: dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(data_cfg.get("pin_memory", device.type == "cuda")),
    }
    if workers:
        loader_options["persistent_workers"] = bool(data_cfg.get("persistent_workers", True))
        loader_options["prefetch_factor"] = max(1, int(data_cfg.get("prefetch_factor", 2)))
    batch_size = int(train_cfg.get("batch_size", 8))
    if batch_size < 1:
        raise ValueError("train.batch_size must be at least 1")
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, drop_last=True,
        collate_fn=train_collator, **loader_options,
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, drop_last=False,
        collate_fn=val_collator, **loader_options,
    )
    if len(train_loader) == 0:
        raise RuntimeError("train loader is empty; add data or reduce batch_size")

    model = CogitronSeq2Seq.from_config(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
        betas=tuple(float(x) for x in train_cfg.get("betas", [0.9, 0.95])),
    )
    scaler_enabled = device.type == "cuda" and dtype == torch.float16
    scaler_cls = getattr(torch, "amp", None)
    scaler_cls = getattr(scaler_cls, "GradScaler", None) if scaler_cls else None
    scaler = scaler_cls("cuda", enabled=scaler_enabled) if scaler_cls else torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    output_dir = Path(train_cfg.get("output_dir", "checkpoints/seq2seq"))
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save a self-contained tokenizer copy with the newly registered sentinel
    # tokens. Checkpoints must never depend on a mutated external tokenizer.
    tokenizer_output = output_dir / "tokenizer"
    tokenizer.save(tokenizer_output)
    tokenizer_path = tokenizer_output
    resume_path = train_cfg.get("resume") or (output_dir / "latest.pt")
    start_step = 0
    resumed_tokens_seen = 0
    resumed_best_val_loss = float("inf")
    if resume_path and Path(resume_path).exists():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
            raise ValueError(f"invalid encoder-decoder checkpoint: {resume_path}")
        if checkpoint.get("model_cfg") != model_cfg:
            raise ValueError("checkpoint architecture differs from current model config")
        model.load_state_dict(checkpoint["model_state"])
        if checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_step = int(checkpoint.get("step", 0))
        resumed_tokens_seen = int(checkpoint.get("tokens_seen", 0))
        if "tokens_seen" not in checkpoint:
            metrics_path = output_dir / "metrics.jsonl"
            if metrics_path.exists():
                metric_lines = metrics_path.read_text(encoding="utf-8").splitlines()
                if metric_lines:
                    resumed_tokens_seen = int(json.loads(metric_lines[-1]).get("tokens_seen", 0))
        saved_val_loss = checkpoint.get("val_loss")
        if saved_val_loss is not None:
            resumed_best_val_loss = float(saved_val_loss)
        rng = checkpoint.get("rng_state")
        if isinstance(rng, dict):
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        if log:
            log(f"resumed encoder-decoder checkpoint at step {start_step}")

    max_steps = int(train_cfg.get("max_steps", 1000))
    eval_every = int(train_cfg.get("eval_every", 100))
    save_every = int(train_cfg.get("save_every", 250))
    log_every = int(train_cfg.get("log_every", 20))
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    if max_steps < 1 or min(eval_every, save_every, log_every, grad_accum) < 1:
        raise ValueError("max_steps and training intervals/grad_accum_steps must be positive")
    if max_grad_norm <= 0 or not math.isfinite(max_grad_norm):
        raise ValueError("train.max_grad_norm must be finite and positive")
    aux_coef = float(train_cfg.get("moe_aux_loss_coef", 0.01))
    if aux_coef < 0 or not math.isfinite(aux_coef):
        raise ValueError("train.moe_aux_loss_coef must be finite and non-negative")

    def rng_state():
        return {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            **({"cuda": torch.cuda.get_rng_state_all()} if torch.cuda.is_available() else {}),
        }

    def save(path: Path, step: int, val_loss: float | None = None):
        payload = {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            "model_cfg": model_cfg, "step": step, "rng_state": rng_state(),
            "val_loss": val_loss, "tokens_seen": tokens_seen,
            "sentinel_token_ids": list(data_cfg["sentinel_token_ids"]),
            "pad_token_id": int(data_cfg["pad_token_id"]),
            "eos_token_id": int(tokenizer.eos_token_id),
            "decoder_start_token_id": int(data_cfg["decoder_start_token_id"]),
            "tokenizer_path": str(tokenizer_path),
        }
        _atomic_save(payload, path)

    if log:
        total_params = sum(p.numel() for p in model.parameters())
        log(f"seq2seq {total_params:,} parameters · {device} · {precision} · {len(train_data):,} train chunks")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation_count = 0
    best_val_loss = resumed_best_val_loss
    iterator = iter(train_loader)
    recent: list[float] = []
    step = start_step
    tokens_seen = resumed_tokens_seen
    started = time.time()
    while step < max_steps:
        if should_stop is not None and should_stop():
            if accumulation_count:
                scale = grad_accum / accumulation_count
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulation_count = 0
            save(output_dir / "latest.pt", step)
            raise RuntimeError("encoder-decoder training stopped by request")
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = _move_batch(raw, device)
        with _autocast(device, dtype):
            result = model(
                batch["input_ids"], batch["decoder_input_ids"],
                attention_mask=batch["attention_mask"],
                decoder_attention_mask=batch["decoder_attention_mask"],
            )
            token_loss = F.cross_entropy(
                result["logits"].flatten(0, 1), batch["labels"].flatten(),
                ignore_index=-100,
            )
            loss = token_loss + aux_coef * result["aux_loss"]
        (loss / grad_accum).backward()
        accumulation_count += 1
        recent.append(float(token_loss.detach().item()))
        recent = recent[-log_every:]
        tokens_seen += int((batch["labels"] != -100).sum().item())
        step += 1

        if accumulation_count == grad_accum or step == max_steps:
            if accumulation_count < grad_accum:
                scale = grad_accum / accumulation_count
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulation_count = 0

        val_loss = None
        if step % eval_every == 0 or step == max_steps:
            # Rewind validation corruption RNG so every checkpoint is
            # measured on exactly the same masked validation examples.
            val_collator.generator.manual_seed(seed + 2)
            metrics = evaluate_seq2seq(model, val_loader, device, dtype=dtype)
            val_loss = metrics["loss"]
            with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "step": step, "train_loss": sum(recent) / max(1, len(recent)),
                    "val_loss": val_loss, "val_aux_loss": metrics["aux_loss"],
                    "tokens_seen": tokens_seen, "elapsed_sec": time.time() - started,
                }) + "\n")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save(output_dir / "best.pt", step, val_loss)
            if log:
                log(f"step {step}/{max_steps} · train {sum(recent)/max(1,len(recent)):.4f} · val {val_loss:.4f}")
        elif step % log_every == 0 and log:
            log(f"step {step}/{max_steps} · train {sum(recent)/max(1,len(recent)):.4f}")

        if step % save_every == 0 or step == max_steps:
            save(output_dir / f"step_{step}.pt", step, val_loss)
            save(output_dir / "latest.pt", step, val_loss)

    return {
        "output_dir": str(output_dir), "steps": step,
        "latest": str(output_dir / "latest.pt"), "tokens_seen": tokens_seen,
    }


if __name__ == "__main__":
    import argparse

    from cogitron.config import load_config

    parser = argparse.ArgumentParser(description="Cogitron encoder-decoder span-corruption pretraining")
    parser.add_argument("--config", default="configs/seq2seq_pretrain.yaml")
    args = parser.parse_args()
    result = pretrain_seq2seq(load_config(args.config), log=print)
    print(json.dumps(result, indent=2))
