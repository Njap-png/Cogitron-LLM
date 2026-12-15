"""Cogitron autonomous dashboard — FastAPI + live control plane."""

import json
import os
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cogitron import __version__
from cogitron.config import deep_update, load_config, save_config
from cogitron.dashboard.jobs import JobBusyError, JobManager
from cogitron.security import resolve_project_path, validate_ingest_source
from cogitron.model.params import estimate_parameters

PRESETS: list[dict[str, Any]] = [
    {
        "id": "wikitext",
        "name": "WikiText-2",
        "source": "hf://wikitext/wikitext-2-raw-v1",
        "note": "classic language-modelling benchmark",
        "kind": "hf",
        "max_samples": 3000,
    },
    {
        "id": "tinystories",
        "name": "TinyStories",
        "source": "hf://roneneldan/TinyStories",
        "note": "simple English stories · fast signal",
        "kind": "hf",
        "max_samples": 5000,
    },
    {
        "id": "codeparrot",
        "name": "CodeParrot clean",
        "source": "hf://codeparrot/codeparrot-clean",
        "note": "Python source code",
        "kind": "hf",
        "max_samples": 2000,
    },
    {
        "id": "shakespeare",
        "name": "Tiny Shakespeare",
        "source": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "note": "direct .txt URL · ~1 MB",
        "kind": "url",
        "max_samples": None,
    },
    {
        "id": "alice",
        "name": "Alice in Wonderland",
        "source": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "note": "direct .txt URL · Gutenberg",
        "kind": "url",
        "max_samples": None,
    },
]


def create_app(project_root: Path | None = None) -> FastAPI:
    root = (project_root or Path.cwd()).resolve()
    static_dir = Path(__file__).resolve().parent / "static"
    jobs = JobManager(root)

    app = FastAPI(title="Cogitron", version=__version__)
    app.state.jobs = jobs
    app.state.root = root

    # ------------------------------------------------------------------ helpers
    def _resolve(value: str | Path) -> Path:
        return resolve_project_path(root, value)

    def _config_path(value: str | None) -> Path:
        try:
            return jobs.resolve_config(value)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def _submit_job(kind: str, fn):
        try:
            return jobs.submit(kind, fn)
        except JobBusyError as exc:
            raise HTTPException(409, str(exc)) from exc

    def _rel(value: str | Path) -> str:
        path = Path(value)
        try:
            return str(path.resolve().relative_to(root))
        except ValueError:
            return str(path)

    def _health() -> dict[str, Any]:
        # Import torch lazily so the dashboard binds and paints before the
        # (heavy) PyTorch runtime finishes loading on cold Windows starts.
        import torch

        from cogitron.utils import resolve_device

        return {
            "ok": True,
            "version": __version__,
            "pytorch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "device": str(resolve_device("auto")),
            "project_root": str(root),
        }

    def _parameters(cfg: dict[str, Any]) -> dict[str, int]:
        try:
            return estimate_parameters(cfg.get("model", {}))
        except Exception:  # noqa: BLE001
            return {"total": 0, "trainable": 0}

    def _data_status(cfg: dict[str, Any]) -> dict[str, Any]:
        data_cfg = cfg.get("data", {})
        processed = _resolve(data_cfg.get("processed_dir", "data/processed"))
        tok_dir = processed / "tokenizer"
        tokenizer_ready = (tok_dir / "tokenizer_config.json").exists() or (
            tok_dir / "tokenizer.json"
        ).exists()
        train_path = _resolve(data_cfg.get("train_path") or processed / "train")
        val_path = _resolve(data_cfg.get("val_path") or processed / "val")
        meta: dict[str, Any] | None = None
        meta_path = processed / "ingest_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = None
        return {
            "ready": bool(tokenizer_ready and train_path.exists()),
            "tokenizer_ready": tokenizer_ready,
            "train_exists": train_path.exists(),
            "val_exists": val_path.exists(),
            "processed_dir": _rel(processed),
            "meta": meta,
        }

    def _latest_checkpoint() -> dict[str, Any]:
        candidates: list[Path] = [
            root / "checkpoints" / "pretrain" / "latest.pt",
            root / "checkpoints" / "rsi" / "latest.pt",
        ]
        evolve_dir = root / "checkpoints" / "evolve"
        if evolve_dir.exists():
            candidates += list(evolve_dir.glob("gen_*/pretrain/latest.pt"))
            candidates += list(evolve_dir.glob("gen_*/rsi/latest.pt"))
            candidates += list(evolve_dir.glob("grown_gen_*/latest.pt"))
        existing = [path for path in candidates if path.exists()]
        if not existing:
            return {"exists": False}
        latest = max(existing, key=lambda p: p.stat().st_mtime)
        stat = latest.stat()
        info: dict[str, Any] = {
            "exists": True,
            "path": _rel(latest),
            "size_mb": round(stat.st_size / (1024 * 1024), 1),
            "updated": stat.st_mtime,
            "step": None,
            "params": None,
            "model": None,
        }
        sidecar = latest.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
            params = meta.get("params")
            if isinstance(params, int):
                params = {"total": params, "trainable": params}
            if not params and meta.get("model_cfg"):
                params = _parameters({"model": meta["model_cfg"]})
            info.update(
                step=meta.get("step"),
                params=params,
                model=meta.get("model_cfg"),
            )
        return info

    def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if limit is not None:
            lines = lines[-limit:]
        rows: list[dict[str, Any]] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
        return rows

    def _metrics_series() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        def add(rel: str, source: str, limit: int = 250) -> None:
            for obj in _read_jsonl(root / rel, limit=limit):
                obj = dict(obj)
                obj["_source"] = source
                rows.append(obj)

        add("checkpoints/pretrain/metrics.jsonl", "pretrain")
        add("checkpoints/rsi/history.jsonl", "rsi", limit=80)
        add("checkpoints/evolve/evolution.jsonl", "evolve", limit=80)
        evolve_dir = root / "checkpoints" / "evolve"
        if evolve_dir.exists():
            for metrics_file in sorted(evolve_dir.glob("gen_*/pretrain/metrics.jsonl")):
                gen_name = metrics_file.parents[1].name
                for obj in _read_jsonl(metrics_file, limit=80):
                    obj = dict(obj)
                    obj["_source"] = f"evolve/{gen_name}"
                    rows.append(obj)
            for metrics_file in sorted(evolve_dir.glob("gen_*/rsi/metrics.jsonl")):
                gen_name = metrics_file.parents[1].name
                for obj in _read_jsonl(metrics_file, limit=80):
                    obj = dict(obj)
                    obj["_source"] = f"evolve/{gen_name}/rsi"
                    rows.append(obj)

        # Keep only the newest portion, preserving order.
        return rows[-400:]

    def _evolution() -> dict[str, Any]:
        events = _read_jsonl(root / "checkpoints" / "evolve" / "evolution.jsonl", limit=60)
        state_path = root / "checkpoints" / "evolve" / "evolve_state.json"
        state: dict[str, Any] = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = {}
        return {"events": events, "state": state}

    def _jobs_snapshot() -> dict[str, Any]:
        all_jobs = jobs.list_jobs()
        active = [j for j in all_jobs if j["status"] in {"queued", "running"}]
        return {"active": active, "recent": all_jobs[:12]}

    def _status() -> dict[str, Any]:
        cfg_path = jobs.resolve_config(None)
        cfg: dict[str, Any] = {}
        if cfg_path.exists():
            cfg = load_config(cfg_path)
        series = _metrics_series()
        with_loss = [row for row in series if isinstance(row.get("val_loss"), (int, float))]
        latest = with_loss[-1] if with_loss else {}
        return {
            "health": _health(),
            "config": {
                "path": _rel(cfg_path),
                "config": cfg,
                "parameters": _parameters(cfg),
            },
            "data": _data_status(cfg),
            "checkpoint": _latest_checkpoint(),
            "evolution": _evolution(),
            "metrics": {
                "count": len(series),
                "latest": {
                    "val_loss": latest.get("val_loss"),
                    "train_loss": latest.get("train_loss"),
                    "step": latest.get("step"),
                    "source": latest.get("_source"),
                },
                "series": series,
            },
            "jobs": _jobs_snapshot(),
            "autopilot": {
                "running": any(job["kind"] == "autopilot" for job in _jobs_snapshot()["active"])
            },
        }

    def _ensure_idle() -> None:
        busy = jobs.busy()
        if busy is not None:
            raise HTTPException(409, f"job '{busy.kind}' is already running — stop it first")

    def _clear_stop() -> None:
        stop = root / "checkpoints" / "evolve" / "STOP"
        if stop.exists():
            stop.unlink()

    def _ingest_into(
        job,
        cfg: dict[str, Any],
        *,
        source: str,
        max_samples: int | None = None,
        tokenizer: str | None = None,
        split: str | None = None,
        text_column: str | None = None,
        train_ratio: float | None = None,
    ) -> dict[str, Any]:
        from cogitron.data.ingest import ingest, normalize_source

        source = validate_ingest_source(source, root)
        if tokenizer:
            cfg.setdefault("tokenizer", {})["backend"] = tokenizer
        data_cfg = cfg.setdefault("data", {})
        old_vocab = int(cfg.get("model", {}).get("vocab_size", 0) or 0)
        out_path = _resolve(data_cfg.get("processed_dir", "data/processed"))
        jobs._log(job, f"source -> {normalize_source(source)}")
        meta = ingest(
            source,
            out_path,
            text_column=text_column or data_cfg.get("text_column", "text"),
            train_ratio=float(train_ratio if train_ratio is not None else data_cfg.get("train_ratio", 0.95)),
            max_samples=max_samples if max_samples is not None else data_cfg.get("max_samples"),
            seed=int(data_cfg.get("shuffle_seed", 42)),
            tokenizer_cfg=cfg.get("tokenizer"),
            split=split or None,
        )
        data_cfg["processed_dir"] = str(out_path)
        data_cfg["train_path"] = meta["train_path"]
        data_cfg["val_path"] = meta["val_path"]
        if text_column:
            data_cfg["text_column"] = text_column
        cfg.setdefault("model", {})["vocab_size"] = meta["vocab_size"]
        if old_vocab and old_vocab != int(meta["vocab_size"]):
            # Old checkpoint no longer matches the embedding table.
            cfg.setdefault("train", {})["resume"] = None
        cfg.setdefault("rsi", {})["generate_prompts_path"] = meta["rsi_prompts_path"]
        live = jobs.save_live(cfg)
        jobs._log(
            job,
            f"ingested {meta['num_texts']:,} docs · vocab {meta['vocab_size']:,} · saved {_rel(live)}",
        )
        return meta

    # ------------------------------------------------------------------- health
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return _health()

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return _status()

    @app.get("/api/presets")
    def presets() -> dict[str, Any]:
        return {"presets": PRESETS}

    # ------------------------------------------------------------------- config
    @app.get("/api/config")
    def get_config(path: str | None = None) -> dict[str, Any]:
        cfg_path = _config_path(path)
        if not cfg_path.exists():
            raise HTTPException(404, f"Config not found: {cfg_path}")
        cfg = load_config(cfg_path)
        return {
            "path": _rel(cfg_path),
            "config": cfg,
            "parameters": _parameters(cfg),
        }

    class ConfigPatch(BaseModel):
        path: str | None = Field(default=None, max_length=512)
        patch: dict[str, Any] = Field(default_factory=dict)
        save_live: bool = True

    @app.post("/api/config")
    def patch_config(body: ConfigPatch) -> dict[str, Any]:
        cfg_path = _config_path(body.path)
        cfg = load_config(cfg_path) if cfg_path.exists() else load_config(root / "configs/default.yaml")
        cfg = deep_update(cfg, body.patch)
        model = cfg.get("model", {})
        if int(model.get("emb_dim", 0)) and int(model.get("n_heads", 1)):
            if int(model["emb_dim"]) % int(model["n_heads"]) != 0:
                raise HTTPException(400, "model.emb_dim must be divisible by model.n_heads")
        if body.save_live:
            out = jobs.save_live(cfg)
        else:
            save_config(cfg, cfg_path)
            out = cfg_path
        return {"path": _rel(out), "config": cfg, "parameters": _parameters(cfg)}

    # ------------------------------------------------------------------ metrics
    @app.get("/api/metrics")
    def metrics() -> dict[str, Any]:
        return {"rows": _metrics_series()}

    @app.get("/api/evolution")
    def evolution() -> dict[str, Any]:
        return _evolution()

    # --------------------------------------------------------------------- jobs
    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = jobs.cancel(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job.to_dict()

    # -------------------------------------------------------------------- ingest
    class IngestBody(BaseModel):
        source: str = Field(min_length=1, max_length=2048)
        config: str | None = Field(default=None, max_length=512)
        max_samples: int | None = Field(default=None, ge=1, le=5_000_000)
        tokenizer: str | None = Field(default=None, max_length=64)
        split: str | None = Field(default=None, max_length=128)
        text_column: str | None = Field(default=None, max_length=256)
        train_ratio: float | None = Field(default=None, gt=0, lt=1)

    @app.post("/api/ingest")
    def start_ingest(body: IngestBody) -> dict[str, Any]:
        _ensure_idle()

        def run(job):
            cfg = jobs.load_cfg(body.config)
            os.chdir(root)
            return _ingest_into(
                job,
                cfg,
                source=body.source,
                max_samples=body.max_samples,
                tokenizer=body.tokenizer,
                split=body.split,
                text_column=body.text_column,
                train_ratio=body.train_ratio,
            )

        job = _submit_job("ingest", run)
        return job.to_dict()

    # ------------------------------------------------------------------ pretrain
    class TrainBody(BaseModel):
        config: str | None = Field(default=None, max_length=512)
        max_steps: int | None = Field(default=None, ge=1, le=10_000_000)
        batch_size: int | None = Field(default=None, ge=1, le=1024)
        learning_rate: float | None = Field(default=None, gt=0, le=1)
        device: str | None = Field(default=None, max_length=16)
        eval_every: int | None = Field(default=None, ge=1, le=10_000_000)
        save_every: int | None = Field(default=None, ge=1, le=10_000_000)

    @app.post("/api/pretrain")
    def start_pretrain(body: TrainBody) -> dict[str, Any]:
        _ensure_idle()

        def run(job):
            from cogitron.train.pretrain import checkpoint_step, effective_resume, pretrain

            cfg = jobs.load_cfg(body.config)
            data = _data_status(cfg)
            if not data["ready"]:
                raise RuntimeError("No prepared dataset yet — paste a URL on the Data page first.")
            if body.max_steps is not None:
                # UI budget means *new* steps on top of the resumed checkpoint
                # (explicit `train.resume`, or the auto-resumed latest.pt).
                cfg["train"]["max_steps"] = checkpoint_step(
                    effective_resume(cfg["train"])
                ) + max(1, body.max_steps)
            if body.batch_size is not None:
                cfg["train"]["batch_size"] = body.batch_size
            if body.learning_rate is not None:
                cfg["train"]["learning_rate"] = body.learning_rate
            if body.device is not None:
                cfg["train"]["device"] = body.device
            if body.eval_every is not None:
                cfg["train"]["eval_every"] = body.eval_every
            if body.save_every is not None:
                cfg["train"]["save_every"] = body.save_every
            jobs.save_live(cfg)
            os.chdir(root)
            jobs._log(
                job,
                f"pretrain · steps {cfg['train']['max_steps']} · batch {cfg['train']['batch_size']}",
            )
            result = pretrain(
                cfg,
                should_stop=lambda: job.cancel_requested,
                log=lambda message: jobs._log(job, message),
            )
            jobs._log(job, f"checkpoint {result.get('latest')}")
            return result

        job = _submit_job("pretrain", run)
        return job.to_dict()

    # ----------------------------------------------------------------------- rsi
    class RsiBody(BaseModel):
        config: str | None = Field(default=None, max_length=512)
        cycles: int | None = Field(default=None, ge=1, le=1000)

    @app.post("/api/rsi")
    def start_rsi(body: RsiBody) -> dict[str, Any]:
        _ensure_idle()

        def run(job):
            from cogitron.train.rsi import run_rsi

            _clear_stop()
            cfg = jobs.load_cfg(body.config)
            if body.cycles is not None:
                cfg.setdefault("rsi", {})["cycles"] = body.cycles
            jobs.save_live(cfg)
            os.chdir(root)
            jobs._log(job, f"RSI · cycles {cfg['rsi'].get('cycles')}")
            return run_rsi(
                cfg,
                should_stop=lambda: job.cancel_requested,
                log=lambda message: jobs._log(job, message),
            )

        job = _submit_job("rsi", run)
        return job.to_dict()

    # -------------------------------------------------------------------- evolve
    class EvolveBody(BaseModel):
        config: str | None = Field(default=None, max_length=512)
        autonomous: bool = False
        max_generations: int | None = Field(default=None, ge=1, le=1000)
        run_rsi: bool | None = None
        rsi_cycles: int | None = Field(default=1, ge=1, le=1000)
        rsi_samples: int | None = Field(default=16, ge=1, le=100_000)

    @app.post("/api/evolve")
    def start_evolve(body: EvolveBody) -> dict[str, Any]:
        _ensure_idle()

        def run(job):
            from cogitron.train.evolve import evolve_once, run_autonomous

            _clear_stop()
            os.chdir(root)
            cfg_path = _config_path(body.config)
            cfg = load_config(cfg_path)
            if body.max_generations is not None:
                cfg.setdefault("evolve", {})["max_generations"] = body.max_generations
            if body.run_rsi is not None:
                cfg.setdefault("evolve", {})["run_rsi_each_gen"] = body.run_rsi
            rsi_cfg = cfg.setdefault("rsi", {})
            if body.rsi_cycles is not None:
                rsi_cfg["cycles"] = max(1, int(body.rsi_cycles))
            if body.rsi_samples is not None:
                rsi_cfg["samples_per_cycle"] = max(1, int(body.rsi_samples))
            rsi_cfg["steps_per_cycle"] = min(
                int(rsi_cfg.get("steps_per_cycle", 400)),
                int(cfg["train"].get("max_steps", 200)),
            )
            log = lambda message: jobs._log(job, message)  # noqa: E731
            if body.autonomous:
                data = _data_status(cfg)
                if not data["ready"]:
                    raise RuntimeError("Autonomous loop needs data — ingest a dataset first.")
                jobs._log(job, "autonomous loop · pretrain → RSI → grow → repeat")
                jobs.save_live(cfg)
                return run_autonomous(
                    cfg,
                    config_path=root / "configs" / "live.yaml",
                    should_stop=lambda: job.cancel_requested,
                    log=log,
                )
            jobs._log(job, "single growth check")
            return evolve_once(
                cfg,
                config_path=root / "configs" / "live.yaml",
                log=log,
            )

        job = _submit_job("evolve", run)
        return job.to_dict()

    # ----------------------------------------------------------------- autopilot
    class AutopilotBody(BaseModel):
        source: str | None = Field(default=None, min_length=1, max_length=2048)
        config: str | None = Field(default=None, max_length=512)
        max_samples: int | None = Field(default=None, ge=1, le=5_000_000)
        split: str | None = None
        text_column: str | None = None
        tokenizer: str | None = None
        max_steps: int | None = Field(default=200, ge=1, le=10_000_000)
        batch_size: int | None = Field(default=None, ge=1, le=1024)
        learning_rate: float | None = Field(default=None, gt=0, le=1)
        device: str | None = Field(default=None, max_length=16)
        max_generations: int | None = Field(default=3, ge=1, le=1000)
        run_rsi: bool = True
        rsi_cycles: int | None = Field(default=1, ge=1, le=1000)
        rsi_samples: int | None = Field(default=16, ge=1, le=100_000)

    @app.post("/api/autopilot")
    def start_autopilot(body: AutopilotBody) -> dict[str, Any]:
        _ensure_idle()

        def run(job):
            from cogitron.train.evolve import run_autonomous

            _clear_stop()
            cfg_path = jobs.resolve_config(body.config)
            if not cfg_path.exists():
                cfg_path = root / "configs" / "default.yaml"
            cfg = load_config(cfg_path)
            os.chdir(root)

            if body.source:
                jobs._log(job, "autopilot · stage 1/3 · ingesting data")
                _ingest_into(
                    job,
                    cfg,
                    source=body.source,
                    max_samples=body.max_samples,
                    tokenizer=body.tokenizer,
                    split=body.split,
                    text_column=body.text_column,
                )
            else:
                jobs._log(job, "autopilot · stage 1/3 · using existing data")

            data = _data_status(cfg)
            if not data["ready"]:
                raise RuntimeError(
                    "Autopilot needs a dataset. Paste a URL (or ingest one) and try again."
                )

            if body.max_steps is not None:
                cfg["train"]["max_steps"] = body.max_steps
            if body.batch_size is not None:
                cfg["train"]["batch_size"] = body.batch_size
            if body.learning_rate is not None:
                cfg["train"]["learning_rate"] = body.learning_rate
            if body.device is not None:
                cfg["train"]["device"] = body.device
            if body.max_generations is not None:
                cfg.setdefault("evolve", {})["max_generations"] = body.max_generations
            cfg.setdefault("evolve", {})["run_rsi_each_gen"] = bool(body.run_rsi)
            cfg.setdefault("evolve", {})["enabled"] = True
            rsi_cfg = cfg.setdefault("rsi", {})
            if body.rsi_cycles is not None:
                rsi_cfg["cycles"] = max(1, int(body.rsi_cycles))
            if body.rsi_samples is not None:
                rsi_cfg["samples_per_cycle"] = max(1, int(body.rsi_samples))
            rsi_cfg["steps_per_cycle"] = min(
                int(rsi_cfg.get("steps_per_cycle", 400)),
                int(cfg["train"].get("max_steps", 200)),
            )

            live = jobs.save_live(cfg)
            jobs._log(
                job,
                f"autopilot · stage 2/3 · pretrain {cfg['train']['max_steps']} steps × "
                f"{cfg['evolve']['max_generations']} generations",
            )
            result = run_autonomous(
                cfg,
                config_path=live,
                should_stop=lambda: job.cancel_requested,
                log=lambda message: jobs._log(job, message),
            )
            params = result.get("final_params")
            jobs._log(
                job,
                f"autopilot · stage 3/3 · complete · {params:,} params"
                if isinstance(params, int)
                else "autopilot complete",
            )
            return result

        job = _submit_job("autopilot", run)
        return job.to_dict()

    # ------------------------------------------------------------------ generate
    class GenerateBody(BaseModel):
        prompt: str = Field(min_length=1, max_length=20_000)
        checkpoint: str | None = Field(default=None, max_length=1024)
        max_new_tokens: int = Field(default=80, ge=0, le=4096)
        temperature: float = Field(default=0.9, ge=0, le=2)
        top_k: int = Field(default=50, ge=0, le=100_000)

    @app.post("/api/generate")
    def do_generate(body: GenerateBody) -> dict[str, Any]:
        from cogitron.generate import generate_from_checkpoint

        os.chdir(root)
        ckpt = body.checkpoint
        if ckpt:
            ckpt_path = _resolve(ckpt)
            if not ckpt_path.is_file():
                raise HTTPException(404, "Checkpoint not found inside the project directory")
        else:
            info = _latest_checkpoint()
            if not info.get("exists"):
                raise HTTPException(404, "No checkpoint found. Run pretraining first.")
            ckpt_path = root / info["path"]

        cfg = jobs.load_cfg(None) if jobs.resolve_config(None).exists() else {}
        processed = _resolve((cfg.get("data") or {}).get("processed_dir", "data/processed"))
        tok = processed / "tokenizer"
        text = generate_from_checkpoint(
            ckpt_path,
            body.prompt,
            tokenizer_dir=tok,
            max_new_tokens=body.max_new_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
        )
        return {"text": text, "checkpoint": _rel(ckpt_path)}

    # ---------------------------------------------------------------------- stop
    def _request_stop() -> dict[str, Any]:
        stop = root / "checkpoints" / "evolve" / "STOP"
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop\n", encoding="utf-8")
        cancelled = jobs.cancel_all()
        return {"status": "stop_requested", "path": _rel(stop), "cancelled": cancelled}

    @app.post("/api/autonomous/stop")
    def stop_autonomous() -> dict[str, Any]:
        return _request_stop()

    @app.post("/api/stop")
    def stop_all() -> dict[str, Any]:
        return _request_stop()

    # ----------------------------------------------------------------- SPA routes
    @app.get("/")
    @app.get("/data")
    @app.get("/train")
    @app.get("/evolve")
    @app.get("/generate")
    @app.get("/metrics")
    @app.get("/ingest")
    @app.get("/pretrain")
    @app.get("/dashboard")
    def spa() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.on_event("shutdown")
    def _shutdown_jobs() -> None:
        jobs.shutdown(timeout=5.0)

    return app


def run_dashboard(
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    project_root: Path | None = None,
) -> None:
    root = (project_root or Path.cwd()).resolve()
    app = create_app(root)
    url = f"http://{host}:{port}/"
    if open_browser:
        # Give uvicorn a moment to bind before the browser hits it.
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"\n  Cogitron dashboard -> {url}")
    print(f"    Data      {url}data")
    print(f"    Train     {url}train")
    print(f"    Evolve    {url}evolve")
    print(f"    Generate  {url}generate")
    print(f"    Metrics   {url}metrics\n")
    uvicorn.run(app, host=host, port=port, log_level="info")
