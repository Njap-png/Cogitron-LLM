"""Supervised prompt-to-response training for Cogitron's encoder-decoder model."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cogitron.data.seq2seq_pairs import PromptResponseCollator, PromptResponseDataset
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prompt_conditioning_margin_loss(
    correct_loss: torch.Tensor,
    shuffled_loss: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Penalize cases where the correct prompt is not more useful than a mismatched one.

    The cyclic batch permutation used by the trainer supplies mismatched
    prompt/response pairs without introducing extra dataset labels.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")
    return F.relu(float(margin) + correct_loss - shuffled_loss)

def mismatched_prompt_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Select rows whose cyclically shuffled prompt is token-distinct.

    Duplicate prompts in a batch are excluded so they are not treated as
    negative examples for one another.
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must have the same [batch, time] shape")
    if input_ids.size(0) < 2:
        return torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
    shuffled_ids = torch.roll(input_ids, shifts=1, dims=0)
    shuffled_mask = torch.roll(attention_mask, shifts=1, dims=0)
    same_ids = input_ids.eq(shuffled_ids).all(dim=1)
    same_mask = attention_mask.eq(shuffled_mask).all(dim=1)
    return ~(same_ids & same_mask)


def example_balanced_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Average each response's mean token loss, then average responses equally.

    This prevents long target sequences from receiving proportionally more
    weight solely because they contain more tokens.
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits and labels must have compatible shapes: logits [batch, time, vocab], labels [batch, time]")
    token_losses = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    valid = labels.ne(-100)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("every example must contain at least one valid target token")
    per_example = token_losses.masked_fill(~valid, 0).sum(dim=1) / counts
    return per_example.mean()


def task_family_balanced_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    families: list[str],
    family_weights: dict[str, float],
) -> torch.Tensor:
    """Compute a weighted mean of per-family token losses.

    Family weights should be derived from the training split only. Averaging
    within each represented family prevents large families from dominating;
    inverse-square-root frequency weights provide a conservative rare-family
    correction rather than the high variance of full inverse-frequency weights.
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits must be [batch, time, vocab] and labels [batch, time]")
    if len(families) != labels.size(0):
        raise ValueError("families must contain one name per batch row")
    token_losses = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    valid = labels.ne(-100)
    weighted_sum = logits.new_zeros((), dtype=torch.float32)
    weight_total = 0.0
    for family in sorted(set(families)):
        weight = float(family_weights.get(family, 1.0))
        if not torch.isfinite(torch.tensor(weight)) or weight <= 0:
            raise ValueError("family weights must be finite and positive")
        rows = torch.tensor(
            [name == family for name in families], device=labels.device, dtype=torch.bool
        )[:, None]
        mask = valid & rows
        count = mask.sum()
        if count.item() == 0:
            continue
        weighted_sum = weighted_sum + weight * token_losses.masked_fill(~mask, 0).sum() / count
        weight_total += weight
    if weight_total == 0:
        raise ValueError("batch contains no valid target tokens")
    return weighted_sum / weight_total


def _evaluate(model, loader, device, dtype, aux_coef: float, eos_id: int) -> dict[str, Any]:
    del aux_coef  # Reserved for future MoE validation metrics.
    model.eval()
    total_loss = total_correct = total_tokens = 0.0
    total_example_loss = total_examples = 0.0
    eos_tp = eos_fp = eos_fn = 0
    family_stats: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for batch in loader:
            families = batch.get("task_family", ["other"] * batch["input_ids"].size(0))
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled):
                result = model(
                    batch["input_ids"], batch["decoder_input_ids"],
                    batch["attention_mask"], batch["decoder_attention_mask"],
                )
                logits = result["logits"]
            labels = batch["labels"]
            valid = labels.ne(-100)
            predictions = logits.argmax(-1)
            token_losses = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1), ignore_index=-100, reduction="none",
            ).view_as(labels)
            correct = predictions.eq(labels) & valid
            predicted_eos = predictions.eq(eos_id) & valid
            actual_eos = labels.eq(eos_id) & valid
            total_loss += token_losses.sum().item()
            total_correct += correct.sum().item()
            total_tokens += valid.sum().item()
            per_example_counts = valid.sum(dim=1)
            nonempty = per_example_counts.gt(0)
            per_example_losses = token_losses.masked_fill(~valid, 0).sum(dim=1) / per_example_counts.clamp_min(1)
            total_example_loss += per_example_losses[nonempty].sum().item()
            total_examples += nonempty.sum().item()
            eos_tp += (predicted_eos & actual_eos).sum().item()
            eos_fp += (predicted_eos & ~actual_eos).sum().item()
            eos_fn += (~predicted_eos & actual_eos).sum().item()
            for family in sorted(set(families)):
                row_mask = torch.tensor(
                    [name == family for name in families],
                    device=device, dtype=torch.bool,
                )[:, None]
                family_valid = valid & row_mask
                stats = family_stats.setdefault(
                    family, {"loss_sum": 0.0, "correct": 0.0, "tokens": 0.0,
                             "eos_tp": 0.0, "eos_fp": 0.0, "eos_fn": 0.0},
                )
                stats["loss_sum"] += token_losses.masked_fill(~family_valid, 0).sum().item()
                stats["correct"] += (correct & row_mask).sum().item()
                stats["tokens"] += family_valid.sum().item()
                stats["eos_tp"] += (predicted_eos & actual_eos & row_mask).sum().item()
                stats["eos_fp"] += (predicted_eos & ~actual_eos & row_mask).sum().item()
                stats["eos_fn"] += (~predicted_eos & actual_eos & row_mask).sum().item()

    def scores(tp: float, fp: float, fn: float) -> dict[str, float]:
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        return {"eos_precision": precision, "eos_recall": recall,
                "eos_f1": 2 * precision * recall / max(precision + recall, 1e-12)}

    per_family = {}
    for family, stats in sorted(family_stats.items()):
        count = stats["tokens"]
        per_family[family] = {
            "response_loss": stats["loss_sum"] / max(count, 1.0),
            "token_accuracy": stats["correct"] / max(count, 1.0),
            "tokens": int(count),
            **scores(stats["eos_tp"], stats["eos_fp"], stats["eos_fn"]),
        }
    return {
        "response_loss": total_loss / max(total_tokens, 1.0),
        "mean_example_loss": total_example_loss / max(total_examples, 1.0),
        "examples": int(total_examples),
        "token_accuracy": total_correct / max(total_tokens, 1.0),
        "tokens": int(total_tokens),
        **scores(eos_tp, eos_fp, eos_fn),
        "task_metrics": per_family,
    }

def train_supervised(cfg: dict[str, Any], *, log=print) -> dict[str, Any]:
    train_cfg, data_cfg, model_cfg = cfg["train"], cfg["data"], cfg["model"]
    seed = int(train_cfg.get("seed", 42))
    _seed(seed)
    device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(train_cfg.get("dtype"), torch.float32)

    tokenizer = CogitronTokenizer.load(data_cfg["tokenizer_path"])
    pad_id = tokenizer.ensure_pad_token(str(data_cfg.get("pad_token", "<|pad|>")))
    eos_id = int(tokenizer.eos_token_id)
    start_id = int(data_cfg.get("decoder_start_token_id", pad_id))
    model_cfg = dict(model_cfg)
    model_cfg["vocab_size"] = tokenizer.vocab_size
    # PAD doubles as decoder-start input, but must never be a predicted target.
    # The model masks its PAD output logit so it is excluded from the softmax.
    model_cfg["pad_token_id"] = pad_id
    model = CogitronSeq2Seq(model_cfg).to(device)
    initial_checkpoint = train_cfg.get("initial_checkpoint")
    if initial_checkpoint:
        payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state" not in payload:
            raise ValueError("initial_checkpoint must contain model_state")
        if int(payload.get("pad_token_id", -1)) != pad_id or int(payload.get("eos_token_id", -1)) != eos_id:
            raise ValueError("Initial checkpoint tokenizer special-token IDs do not match")
        saved_cfg = dict(payload.get("model_cfg", {}))
        for key, value in model_cfg.items():
            if key in saved_cfg and saved_cfg[key] != value:
                raise ValueError(f"Initial checkpoint architecture mismatch for {key}: {saved_cfg[key]} != {value}")
        model.load_state_dict(payload["model_state"], strict=True)
        log(f"Initialized from pretrained checkpoint: {initial_checkpoint}")
        del payload
    collator = PromptResponseCollator(pad_token_id=pad_id, decoder_start_token_id=start_id)
    train_set = PromptResponseDataset(data_cfg["train_path"], tokenizer,
        max_source_length=int(model_cfg["max_source_length"]), max_target_length=int(model_cfg["max_target_length"]))
    val_set = PromptResponseDataset(data_cfg["val_path"], tokenizer,
        max_source_length=int(model_cfg["max_source_length"]), max_target_length=int(model_cfg["max_target_length"]))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=int(train_cfg["batch_size"]), shuffle=True,
        collate_fn=collator, num_workers=int(data_cfg.get("num_workers", 0)), generator=generator)
    val_loader = DataLoader(val_set, batch_size=int(train_cfg["eval_batch_size"]), shuffle=False, collate_fn=collator)
    family_counts: dict[str, int] = {}
    for _, _, family in train_set.rows:
        family_counts[family] = family_counts.get(family, 0) + 1
    # Inverse-square-root weighting is deliberately gentler than 1/frequency.
    family_weights = {
        family: (count / max(len(train_set), 1)) ** -0.5
        for family, count in family_counts.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.95])))
    output = Path(train_cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output / "tokenizer")
    (output / "config.json").write_text(json.dumps({"model": model_cfg, "pad_token_id": pad_id,
        "eos_token_id": eos_id, "decoder_start_token_id": start_id}, indent=2))
    step = tokens_seen = 0
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    max_steps = int(train_cfg["max_steps"])
    eval_every = int(train_cfg.get("eval_every", 20))
    save_every = int(train_cfg.get("save_every", 20))
    aux_coef = float(train_cfg.get("moe_aux_loss_coef", 0.01))
    optimizer.zero_grad(set_to_none=True)
    history = []
    optimizer_steps = 0
    best_validation_loss = float("inf")
    warmup_steps = int(train_cfg.get("warmup_steps", 0))
    scheduler_type = str(train_cfg.get("scheduler", "constant")).lower()
    if scheduler_type not in {"constant", "cosine"}:
        raise ValueError(f"Unsupported scheduler: {scheduler_type}")
    def lr_scale(current_step: int) -> float:
        if warmup_steps > 0 and current_step <= warmup_steps:
            return max(current_step, 1) / warmup_steps
        if scheduler_type == "constant":
            return 1.0
        decay_steps = max(max_steps - warmup_steps, 1)
        progress = min(max((current_step - warmup_steps) / decay_steps, 0.0), 1.0)
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)
    while step < max_steps:
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled):
                result = model(batch["input_ids"], batch["decoder_input_ids"],
                    batch["attention_mask"], batch["decoder_attention_mask"])
                token_loss = F.cross_entropy(result["logits"].flatten(0, 1),
                    batch["labels"].flatten(), ignore_index=-100)
                task_balance_coef = float(train_cfg.get("task_balance_coef", 0.0))
                example_balance_coef = float(train_cfg.get("example_balance_coef", 0.0))
                if not 0.0 <= task_balance_coef <= 1.0:
                    raise ValueError("train.task_balance_coef must be between 0 and 1")
                if not 0.0 <= example_balance_coef <= 1.0:
                    raise ValueError("train.example_balance_coef must be between 0 and 1")
                balanced_loss = token_loss.new_zeros(())
                example_loss = token_loss.new_zeros(())
                if task_balance_coef > 0:
                    balanced_loss = task_family_balanced_loss(
                        result["logits"], batch["labels"], batch["task_family"], family_weights
                    )
                if example_balance_coef > 0:
                    example_loss = example_balanced_loss(result["logits"], batch["labels"])
                base_loss = (
                    (1.0 - task_balance_coef) * token_loss
                    + task_balance_coef * balanced_loss
                )
                loss = (
                    (1.0 - example_balance_coef) * base_loss
                    + example_balance_coef * example_loss
                    + aux_coef * result["aux_loss"]
                )
                conditioning_loss = token_loss.new_zeros(())
                conditioning_gap = token_loss.new_zeros(())
                conditioning_coef = float(train_cfg.get("prompt_conditioning_coef", 0.0))
                if conditioning_coef > 0 and batch["input_ids"].size(0) > 1:
                    negative_rows = mismatched_prompt_mask(
                        batch["input_ids"], batch["attention_mask"]
                    )
                    if negative_rows.any():
                        shuffled_memory = torch.roll(
                            result["encoder_memory"], shifts=1, dims=0
                        )
                        shuffled_encoder_mask = torch.roll(
                            batch["attention_mask"], shifts=1, dims=0
                        )
                        shuffled_logits, _ = model.decode(
                            batch["decoder_input_ids"],
                            shuffled_memory,
                            shuffled_encoder_mask,
                            batch["decoder_attention_mask"],
                        )
                        labels = batch["labels"]
                        valid = labels.ne(-100)
                        correct_tokens = F.cross_entropy(
                            result["logits"].float().flatten(0, 1),
                            labels.flatten(), ignore_index=-100, reduction="none",
                        ).view_as(labels)
                        shuffled_tokens = F.cross_entropy(
                            shuffled_logits.float().flatten(0, 1),
                            labels.flatten(), ignore_index=-100, reduction="none",
                        ).view_as(labels)
                        counts = valid.sum(dim=1).clamp_min(1)
                        correct_rows = correct_tokens.masked_fill(~valid, 0).sum(dim=1) / counts
                        shuffled_rows = shuffled_tokens.masked_fill(~valid, 0).sum(dim=1) / counts
                        correct_loss = correct_rows[negative_rows].mean()
                        shuffled_loss = shuffled_rows[negative_rows].mean()
                        conditioning_gap = shuffled_loss.detach() - correct_loss.detach()
                        conditioning_loss = prompt_conditioning_margin_loss(
                            correct_loss,
                            shuffled_loss,
                            float(train_cfg.get("prompt_conditioning_margin", 0.2)),
                        )
                        loss = loss + conditioning_coef * conditioning_loss
            (loss / grad_accum).backward()
            tokens_seen += int(batch["labels"].ne(-100).sum().item())
            step += 1
            if step % grad_accum == 0 or step == max_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                optimizer_steps += 1
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % int(train_cfg.get("log_every", 5)) == 0:
                log(
                    f"microbatch={step} response_loss={token_loss.item():.4f} "
                    f"example_balanced_loss={example_loss.item():.4f} "
                    f"prompt_conditioning_loss={conditioning_loss.item():.4f} "
                    f"prompt_conditioning_gap={conditioning_gap.item():.4f} "
                    f"tokens_seen={tokens_seen}"
                )
            if step % eval_every == 0 or step == max_steps:
                metrics = _evaluate(model, val_loader, device, dtype, aux_coef, eos_id)
                metrics.update({"microbatch": step, "tokens_seen": tokens_seen})
                history.append(metrics)
                metrics["learning_rate"] = float(optimizer.param_groups[0]["lr"])
                metrics["optimizer_steps"] = optimizer_steps
                log("validation " + json.dumps(metrics))
                if metrics["response_loss"] < best_validation_loss:
                    best_validation_loss = metrics["response_loss"]
                    best_payload = {"step": step, "optimizer_steps": optimizer_steps,
                        "tokens_seen": tokens_seen, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                        "model_cfg": model_cfg, "pad_token_id": pad_id, "eos_token_id": eos_id,
                        "decoder_start_token_id": start_id, "metrics": metrics}
                    torch.save(best_payload, output / "best.pt")
                (output / "metrics.jsonl").open("a").write(json.dumps(metrics) + "\n")
            if step % save_every == 0 or step == max_steps:
                payload = {"step": step, "optimizer_steps": optimizer_steps,
                    "tokens_seen": tokens_seen, "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "model_cfg": model_cfg, "pad_token_id": pad_id, "eos_token_id": eos_id,
                    "decoder_start_token_id": start_id, "metrics": history[-1] if history else {}}
                torch.save(payload, output / "latest.pt")
            if step >= max_steps:
                break
    return {"steps": step, "optimizer_steps": optimizer_steps,
            "best_validation_loss": best_validation_loss,
            "tokens_seen": tokens_seen, "output_dir": str(output),
            "latest": str(output / "latest.pt"), "train_examples": len(train_set),
            "validation_examples": len(val_set), "validation": history[-1] if history else {}}
