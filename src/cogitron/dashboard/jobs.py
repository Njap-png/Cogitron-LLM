"""Background job runner for the Cogitron dashboard."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from cogitron.config import load_config, save_config
from cogitron.errors import StopRequested

HEAVY_KINDS = {"ingest", "pretrain", "rsi", "evolve", "autopilot"}
MAX_RETAINED_JOBS = 100


class JobBusyError(RuntimeError):
    """Raised when a heavyweight job is already queued or running."""


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued|running|done|error|cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    message: str = ""
    phase: str = "queued"
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_requested: bool = False
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        now = time.time()
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed": round((self.finished_at or now) - (self.started_at or self.created_at), 1),
            "message": self.message,
            "phase": self.phase,
            "result": self.result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "logs": list(self.logs),
        }


class JobManager:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._threads: dict[str, threading.Thread] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)
        return [job.to_dict() for job in jobs]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_jobs(self) -> list[Job]:
        with self._lock:
            return [job for job in self._jobs.values() if job.status in {"queued", "running"}]

    def busy(self) -> Job | None:
        """Return the currently active heavyweight job, if any."""
        for job in self.active_jobs():
            if job.kind in HEAVY_KINDS:
                return job
        return None

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.cancel_requested = True
            job.message = "cancel requested"
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = time.time()
            return job

    def cancel_all(self) -> list[str]:
        with self._lock:
            ids = []
            for job in self._jobs.values():
                if job.status in {"queued", "running"}:
                    job.cancel_requested = True
                    job.message = "cancel requested"
                    ids.append(job.id)
            return ids

    def _log(self, job: Job, msg: str) -> None:
        with self._lock:
            job.logs.append(f"{time.strftime('%H:%M:%S')}  {msg}")
            if len(job.logs) > 600:
                job.logs = job.logs[-600:]
            job.message = msg

    def submit(self, kind: str, fn: Callable[[Job], dict[str, Any] | None]) -> Job:
        job = Job(id=str(uuid.uuid4())[:8], kind=kind)

        def runner() -> None:
            with self._lock:
                if job.cancel_requested:
                    job.status = "cancelled"
                    job.finished_at = time.time()
                    return
                job.status = "running"
                job.phase = "running"
                job.started_at = time.time()
            self._log(job, f"started {kind}")
            try:
                result = fn(job)
                with self._lock:
                    job.result = result or {}
                    if job.cancel_requested:
                        job.status = "cancelled"
                        job.phase = "cancelled"
                        job.message = "cancelled"
                    else:
                        job.status = "done"
                        job.phase = "done"
                        job.message = "completed"
                    job.finished_at = time.time()
                self._log(job, job.status)
            except StopRequested:
                with self._lock:
                    job.status = "cancelled"
                    job.phase = "cancelled"
                    job.message = "cancelled"
                    job.finished_at = time.time()
                self._log(job, "cancelled by user")
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.status = "error"
                    job.phase = "error"
                    job.error = str(exc)
                    job.message = "failed"
                    job.finished_at = time.time()
                self._log(job, f"error: {exc}")
                self._log(job, traceback.format_exc()[-700:])

        t = threading.Thread(target=runner, daemon=True, name=f"cogitron-{kind}-{job.id}")
        with self._lock:
            if kind in HEAVY_KINDS:
                active = next((item for item in self._jobs.values()
                    if item.kind in HEAVY_KINDS and item.status in {"queued", "running"}), None)
                if active is not None:
                    raise JobBusyError(f"job '{active.kind}' is already {active.status}; wait or cancel it first")
            finished = sorted((item for item in self._jobs.values()
                if item.status not in {"queued", "running"}), key=lambda item: item.created_at)
            while len(self._jobs) >= MAX_RETAINED_JOBS and finished:
                expired = finished.pop(0)
                self._jobs.pop(expired.id, None)
                self._threads.pop(expired.id, None)
            self._jobs[job.id] = job
            self._threads[job.id] = t
        t.start()
        return job

    def shutdown(self, timeout: float = 5.0) -> None:
        """Request cancellation and wait briefly for background workers to exit."""
        self.cancel_all()
        with self._lock:
            threads = list(self._threads.values())
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if thread is not threading.current_thread():
                thread.join(remaining)

    def resolve_config(self, config_rel: str | None = None) -> Path:
        if not config_rel:
            live = self.project_root / "configs" / "live.yaml"
            if live.exists():
                return live
            # The ingest pass leaves a resolved config next to the dataset; it
            # describes the model that actually produced the checkpoint, so it
            # is a better default than the aspirational template.
            resolved = self.project_root / "data" / "processed" / "resolved_config.yaml"
            if resolved.exists():
                return resolved
        rel = config_rel or "configs/default.yaml"
        path = Path(rel)
        if not path.is_absolute():
            path = self.project_root / path
        resolved = path.resolve()
        try:
            resolved.relative_to(self.project_root.resolve())
        except ValueError as exc:
            raise ValueError("Config path must stay inside the Cogitron project directory") from exc
        return resolved

    def load_cfg(self, config_rel: str | None = None) -> dict[str, Any]:
        path = self.resolve_config(config_rel)
        return load_config(path)

    def save_live(self, cfg: dict[str, Any]) -> Path:
        path = self.project_root / "configs" / "live.yaml"
        save_config(cfg, path)
        return path
