"""Autonomous parameter evolution — grow the model (without forgetting) as it learns."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from cogitron.config import deep_update, load_config, save_config
from cogitron.errors import StopRequested
from cogitron.model.params import estimate_parameters
from cogitron.train.grow import grow_checkpoint
from cogitron.train.pretrain import checkpoint_step, effective_resume, pretrain
from cogitron.train.rsi import run_rsi

# Re-exported for backwards compatibility with older imports.
__all__ = [
    "propose_growth",
    "evolve_once",
    "run_autonomous",
    "read_latest_val_loss",
]


def _divisible_heads(emb_dim: int, n_heads: int) -> int:
    """Keep emb_dim divisible by n_heads; bump emb_dim if needed."""
    if emb_dim % n_heads == 0:
        return emb_dim
    return emb_dim + (n_heads - emb_dim % n_heads)


def propose_growth(model_cfg: dict[str, Any], evolve_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """
    Return a larger model config, or None if caps are hit.
    Growth policy (config-driven): prefer width, then depth, then context.
    """
    max_emb = int(evolve_cfg.get("max_emb_dim", 1024))
    max_layers = int(evolve_cfg.get("max_n_layers", 24))
    max_ctx = int(evolve_cfg.get("max_context_length", 1024))
    emb_step = int(evolve_cfg.get("emb_dim_step", 64))
    layer_step = int(evolve_cfg.get("n_layers_step", 1))
    ctx_step = int(evolve_cfg.get("context_step", 64))
    prefer = list(evolve_cfg.get("prefer_order") or ["emb_dim", "n_layers", "context_length"])

    new_cfg = dict(model_cfg)
    n_heads = int(new_cfg["n_heads"])
    grew = False

    for axis in prefer:
        if axis == "emb_dim":
            cur = int(new_cfg["emb_dim"])
            if cur + emb_step <= max_emb:
                new_cfg["emb_dim"] = _divisible_heads(cur + emb_step, n_heads)
                grew = True
                break
        elif axis == "n_layers":
            cur = int(new_cfg["n_layers"])
            if cur + layer_step <= max_layers:
                new_cfg["n_layers"] = cur + layer_step
                grew = True
                break
        elif axis == "context_length":
            cur = int(new_cfg["context_length"])
            if cur + ctx_step <= max_ctx:
                new_cfg["context_length"] = cur + ctx_step
                grew = True
                break
        elif axis == "n_heads":
            cur = int(new_cfg["n_heads"])
            max_heads = int(evolve_cfg.get("max_n_heads", 16))
            if cur + 2 <= max_heads and int(new_cfg["emb_dim"]) % (cur + 2) == 0:
                new_cfg["n_heads"] = cur + 2
                grew = True
                break

    return new_cfg if grew else None


def read_latest_val_loss(metrics_path: Path) -> float | None:
    if not metrics_path.exists():
        return None
    last = None
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            last = json.loads(line)
        except json.JSONDecodeError:
            continue
    if not last:
        return None
    return float(last.get("val_loss")) if "val_loss" in last else None


def append_evolution_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def _latest_ckpt(train_dir: Path) -> Path | None:
    for name in ("latest.pt",):
        candidate = train_dir / name
        if candidate.exists():
            return candidate
    return None


def evolve_once(
    cfg: dict[str, Any],
    *,
    config_path: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    If validation loss improved enough vs the last evolve baseline, grow params,
    transplant the learned weights into the larger architecture and persist config.
    """
    evolve_cfg = cfg.setdefault("evolve", {})
    out_dir = Path(evolve_cfg.get("output_dir", "checkpoints/evolve"))
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "evolve_state.json"
    log_path = out_dir / "evolution.jsonl"
    live_cfg_path = Path(evolve_cfg.get("live_config", "configs/live.yaml"))

    train_dir = Path(cfg["train"].get("output_dir", "checkpoints/pretrain"))
    metrics_path = train_dir / "metrics.jsonl"
    val_loss = read_latest_val_loss(metrics_path)

    state: dict[str, Any] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    min_improvement = float(evolve_cfg.get("min_val_loss_improvement", 0.02))
    baseline = state.get("baseline_val_loss")
    generation = int(state.get("generation", 0))

    event: dict[str, Any] = {
        "ts": time.time(),
        "generation": generation,
        "val_loss": val_loss,
        "baseline_val_loss": baseline,
        "action": "hold",
    }

    def persist() -> None:
        save_config(cfg, live_cfg_path)
        if config_path is not None and Path(config_path).resolve() != live_cfg_path.resolve():
            save_config(cfg, config_path)

    def keep_learning_from(latest: Path | None) -> None:
        # Make sure the next pretrain round continues instead of restarting.
        if latest is not None and latest.exists():
            cfg["train"]["resume"] = str(latest)

    if val_loss is None:
        event["action"] = "skip_no_metrics"
        append_evolution_event(log_path, event)
        if log:
            log("evolve: no metrics yet — skipping growth check")
        return event

    if baseline is None:
        state["baseline_val_loss"] = val_loss
        state["generation"] = generation
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        keep_learning_from(_latest_ckpt(train_dir))
        persist()
        event["action"] = "seed_baseline"
        append_evolution_event(log_path, event)
        if log:
            log(f"evolve: seeded baseline val {val_loss:.4f}")
        return event

    improved = (baseline - val_loss) >= min_improvement
    if not improved:
        event["action"] = "hold_no_improvement"
        keep_learning_from(_latest_ckpt(train_dir))
        persist()
        append_evolution_event(log_path, event)
        if log:
            log(
                f"evolve: holding · val {val_loss:.4f} vs baseline {baseline:.4f} "
                f"(needs {min_improvement:.3f} improvement)"
            )
        return event

    grown = propose_growth(cfg["model"], evolve_cfg)
    if grown is None:
        event["action"] = "cap_reached"
        keep_learning_from(_latest_ckpt(train_dir))
        persist()
        append_evolution_event(log_path, event)
        if log:
            log("evolve: architecture caps reached — no further growth")
        return event

    before = dict(cfg["model"])
    before_params = estimate_parameters(before)["total"]
    after_params = estimate_parameters(grown)["total"]

    cfg["model"] = grown
    # slightly lower LR when growing (stability)
    lr_scale = float(evolve_cfg.get("lr_scale_on_grow", 0.85))
    cfg["train"]["learning_rate"] = float(cfg["train"]["learning_rate"]) * lr_scale
    cfg["train"]["resume"] = None

    next_generation = generation + 1
    grown_ckpt: Path | None = None
    latest = _latest_ckpt(train_dir)
    if latest is not None:
        target = out_dir / f"grown_gen_{next_generation}" / "latest.pt"
        try:
            grown_ckpt = grow_checkpoint(
                latest,
                target,
                grown,
                seed=int(cfg["train"].get("seed", 42)),
            )
            cfg["train"]["resume"] = str(grown_ckpt)
            if log:
                log(f"evolve: transplanted weights -> {target}")
        except Exception as exc:  # noqa: BLE001 - fall back to fresh init
            cfg["train"]["resume"] = None
            if log:
                log(f"evolve: weight transplant failed ({exc}) — starting larger model fresh")

    generation = next_generation
    state = {
        "generation": generation,
        "baseline_val_loss": val_loss,
        "model": grown,
        "params": after_params,
        "grown_checkpoint": str(grown_ckpt) if grown_ckpt else None,
        "updated": time.time(),
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    persist()

    event.update(
        {
            "action": "grow",
            "generation": generation,
            "baseline_val_loss": val_loss,
            "before": before,
            "after": grown,
            "params_before": before_params,
            "params_after": after_params,
            "live_config": str(live_cfg_path),
            "grown_checkpoint": str(grown_ckpt) if grown_ckpt else None,
        }
    )
    append_evolution_event(log_path, event)
    if log:
        log(
            f"evolve: GREW -> gen {generation} · {before_params:,} -> {after_params:,} params "
            f"({before['n_layers']}L/{before['emb_dim']}d -> {grown['n_layers']}L/{grown['emb_dim']}d)"
        )
    return event


def run_autonomous(
    cfg: dict[str, Any],
    *,
    config_path: Path | None = None,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Full autonomous loop:
      pretrain (resume) → RSI → evolve (grow + transplant if improved) → repeat
    until max_generations, architecture caps, or a user stop.
    """
    evolve_cfg = cfg.setdefault("evolve", {})
    max_gen = int(evolve_cfg.get("max_generations", 5))
    do_rsi = bool(evolve_cfg.get("run_rsi_each_gen", True))
    history: list[dict[str, Any]] = []

    out_dir = Path(evolve_cfg.get("output_dir", "checkpoints/evolve"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = out_dir / "STOP"

    # First run of a session: continue from the base pretrain checkpoint when
    # the config does not name one, instead of resetting the model.
    base_resume = effective_resume(cfg["train"])
    if base_resume and not cfg["train"].get("resume"):
        cfg["train"]["resume"] = base_resume
        if log:
            log(f"autonomous: resuming from {base_resume}")

    for gen in range(max_gen):
        if stop_flag.exists():
            history.append({"action": "stopped", "generation": gen})
            if log:
                log("autonomous: stop flag detected")
            break
        if should_stop is not None and should_stop():
            raise StopRequested()

        gen_dir = out_dir / f"gen_{gen}"
        # Each generation spends a fresh step budget on top of the resumed
        # checkpoint, so the loop keeps learning instead of stopping at the
        # absolute step count of the first run.
        budget = int(cfg["train"].get("max_steps", 200))
        start_step = checkpoint_step(cfg["train"].get("resume"))
        gen_cfg = deep_update(
            cfg,
            {
                "train": {
                    "output_dir": str(gen_dir / "pretrain"),
                    "max_steps": start_step + max(1, budget),
                }
            },
        )
        if log:
            log(f"autonomous: generation {gen + 1}/{max_gen} · pretraining")
        pre_result = pretrain(gen_cfg, should_stop=should_stop, log=log)

        # Evolve reads metrics from this generation and resumes from its latest ckpt.
        cfg = deep_update(
            cfg,
            {"train": {"output_dir": gen_cfg["train"]["output_dir"], "resume": pre_result["latest"]}},
        )

        rsi_result = None
        if do_rsi and cfg.get("rsi", {}).get("enabled", True):
            if log:
                log(f"autonomous: generation {gen + 1} · RSI")
            rsi_cfg = deep_update(
                cfg,
                {
                    "rsi": {
                        "output_dir": str(gen_dir / "rsi"),
                        "cycles": int(cfg["rsi"].get("cycles", 1)),
                    }
                },
            )
            rsi_result = run_rsi(rsi_cfg, should_stop=should_stop, log=log)
            # RSI produces the newest weights: judge growth and resume from them.
            if rsi_result and Path(rsi_result.get("latest") or "").exists():
                cfg = deep_update(
                    cfg,
                    {
                        "train": {
                            "output_dir": rsi_result["output_dir"],
                            "resume": rsi_result["latest"],
                        }
                    },
                )

        if should_stop is not None and should_stop():
            raise StopRequested()

        ev = evolve_once(cfg, config_path=config_path, log=log)
        history.append({"generation": gen, "pretrain": pre_result, "rsi": rsi_result, "evolve": ev})

        # Reload the live config written by evolve so growth + resume carry over.
        live = Path(evolve_cfg.get("live_config", "configs/live.yaml"))
        if live.exists():
            cfg = load_config(live)

        if ev.get("action") == "cap_reached":
            if log:
                log("autonomous: growth caps reached — stopping")
            break

    state_path = out_dir / "evolve_state.json"
    final_state: dict[str, Any] = {}
    if state_path.exists():
        try:
            final_state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            final_state = {}

    summary = {
        "history": history,
        "final_model": cfg.get("model"),
        "final_params": estimate_parameters(cfg["model"])["total"] if cfg.get("model") else None,
        "generation": int(final_state.get("generation", 0)),
        "live_config": evolve_cfg.get("live_config"),
    }
    (out_dir / "autonomous_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
