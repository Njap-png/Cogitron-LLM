"""Recursive Self-Improvement (RSI): generate → filter → mix → continue pretraining."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import torch
from tqdm import tqdm

from cogitron.config import deep_update, save_config
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.errors import StopRequested
from cogitron.model.gpt import GPTModel, generate_text
from cogitron.train.pretrain import checkpoint_step, effective_resume, load_checkpoint, pretrain
from cogitron.utils import resolve_device


def _load_prompts(path: Path) -> list[str]:
    if not path.exists():
        return [
            "Once upon a time",
            "In the beginning",
            "The purpose of learning is",
            "Scientists discovered that",
        ]
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln]


@torch.no_grad()
def _generate_buffer(
    model: GPTModel,
    tokenizer: CogitronTokenizer,
    prompts: list[str],
    *,
    device: torch.device,
    samples: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    min_chars: int,
    should_stop: Callable[[], bool] | None = None,
) -> list[str]:
    model.eval()
    context = int(model.cfg["context_length"])
    eos_id = tokenizer.eos_token_id
    out: list[str] = []
    if not prompts:
        prompts = ["The"]

    pbar = tqdm(total=samples, desc="rsi-generate")
    i = 0
    min_extra = min(10, max(1, max_new_tokens // 2))
    max_attempts = max(samples * 25, 50)
    attempts = 0
    while len(out) < samples and attempts < max_attempts:
        attempts += 1
        if should_stop is not None and should_stop():
            pbar.close()
            raise StopRequested()
        prompt = prompts[i % len(prompts)]
        i += 1
        ids = tokenizer.encode(prompt)
        if not ids:
            continue
        idx = torch.tensor([ids[-context:]], dtype=torch.long, device=device)
        gen = generate_text(
            model,
            idx,
            max_new_tokens=max_new_tokens,
            context_size=context,
            temperature=temperature,
            top_k=top_k,
            eos_id=eos_id,
        )
        text = tokenizer.decode(gen[0].tolist()).strip()
        # crude quality filter: length + not mostly prompt echo
        if len(text) >= min_chars and len(text) > len(prompt) + min_extra:
            out.append(text)
            pbar.update(1)
    pbar.close()
    return out


def run_rsi(
    cfg: dict[str, Any],
    *,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    rsi_cfg = cfg.get("rsi") or {}
    if not rsi_cfg.get("enabled", True):
        raise RuntimeError("RSI is disabled in config (rsi.enabled: false)")

    device = resolve_device(str(cfg["train"].get("device", "auto")))
    processed = Path(cfg["data"].get("processed_dir", "data/processed"))
    tokenizer = CogitronTokenizer.load(processed / "tokenizer")

    cycles = int(rsi_cfg.get("cycles", 3))
    prompts = _load_prompts(Path(rsi_cfg.get("generate_prompts_path", processed / "rsi_prompts.txt")))

    # Start from the freshest checkpoint we know about (explicit resume, or the
    # latest pretrain checkpoint), else cold start with a pretrain pass.
    pre_dir = Path(cfg["train"].get("output_dir", "checkpoints/pretrain"))
    resume = effective_resume(cfg["train"])
    latest = Path(resume) if resume else pre_dir / "latest.pt"
    if not latest.exists():
        tqdm.write("No pretrain checkpoint found — running initial pretrain before RSI.")
        if log:
            log("no checkpoint yet · pretraining before RSI")
        pretrain(cfg, should_stop=should_stop, log=log)

    rsi_out = Path(rsi_cfg.get("output_dir", "checkpoints/rsi"))
    rsi_out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, rsi_out / "config.yaml")

    buffer: list[str] = []
    history: list[dict[str, Any]] = []

    for cycle in range(1, cycles + 1):
        if should_stop is not None and should_stop():
            raise StopRequested()
        tqdm.write(f"=== RSI cycle {cycle}/{cycles} ===")
        if log:
            log(f"RSI cycle {cycle}/{cycles} · generating {rsi_cfg.get('samples_per_cycle', 64)} samples")
        ckpt_path = latest if cycle == 1 else (rsi_out / "latest.pt")
        if not ckpt_path.exists():
            ckpt_path = pre_dir / "latest.pt"
        model, _, step, _ = load_checkpoint(ckpt_path, device)
        model.to(device)

        generated = _generate_buffer(
            model,
            tokenizer,
            prompts,
            device=device,
            samples=int(rsi_cfg.get("samples_per_cycle", 64)),
            max_new_tokens=int(rsi_cfg.get("max_new_tokens", 128)),
            temperature=float(rsi_cfg.get("temperature", 0.9)),
            top_k=int(rsi_cfg.get("top_k", 50)),
            min_chars=int(rsi_cfg.get("min_chars", 40)),
            should_stop=should_stop,
        )
        buffer.extend(generated)
        # persist buffer
        buf_path = rsi_out / f"buffer_cycle_{cycle}.jsonl"
        with buf_path.open("w", encoding="utf-8") as f:
            for text in generated:
                f.write(json.dumps({"text": text}) + "\n")

        # continue training with mixed RSI data; override steps/output for this cycle
        cycle_start = checkpoint_step(ckpt_path)
        cycle_cfg = deep_update(
            cfg,
            {
                "train": {
                    "max_steps": cycle_start + max(1, int(rsi_cfg.get("steps_per_cycle", 400))),
                    "output_dir": str(rsi_out / f"cycle_{cycle}"),
                    "resume": str(ckpt_path),
                }
            },
        )
        result = pretrain(cycle_cfg, rsi_buffer=buffer, should_stop=should_stop, log=log)
        # promote latest
        src_latest = Path(result["latest"])
        dst_latest = rsi_out / "latest.pt"
        if src_latest.exists() and src_latest.resolve() != dst_latest.resolve():
            shutil.copy2(src_latest, dst_latest)

        # Consolidate the newest cycle metrics at the RSI root so the evolve
        # loop can judge growth on the post-RSI model instead of the pre-RSI one.
        cycle_metrics = Path(result["output_dir"]) / "metrics.jsonl"
        last_row: dict[str, Any] | None = None
        if cycle_metrics.exists():
            rows = [
                json.loads(line)
                for line in cycle_metrics.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if rows:
                last_row = dict(rows[-1])
                last_row["cycle"] = cycle
                with (rsi_out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(last_row) + "\n")

        rec = {
            "cycle": cycle,
            "generated": len(generated),
            "buffer_size": len(buffer),
            "step": int(result.get("steps", 0)),
            "val_loss": (last_row or {}).get("val_loss"),
            **result,
        }
        history.append(rec)
        with (rsi_out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if log:
            log(f"RSI cycle {cycle} done · {len(generated)} samples · buffer {len(buffer)}")

    return {"output_dir": str(rsi_out), "latest": str(rsi_out / "latest.pt"), "cycles": cycles, "history": history}
