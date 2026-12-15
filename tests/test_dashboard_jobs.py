from __future__ import annotations

import threading

import pytest

from cogitron.dashboard.jobs import JobAlreadyRunning, JobManager


def test_exclusive_jobs_reject_concurrent_heavy_work(tmp_path):
    manager = JobManager(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def work(job):
        started.set()
        release.wait(timeout=5)
        return {"ok": True}

    first = manager.submit("pretrain", work, exclusive=True)
    assert started.wait(timeout=2)
    with pytest.raises(JobAlreadyRunning, match="pretrain"):
        manager.submit("evolve", lambda job: {}, exclusive=True)
    release.set()
    thread = manager._threads[first.id]
    thread.join(timeout=2)
    assert manager.get(first.id).status == "done"


def test_cancelled_job_does_not_finish_as_success(tmp_path):
    manager = JobManager(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def work(job):
        started.set()
        release.wait(timeout=5)
        return {"ok": True}

    job = manager.submit("pretrain", work)
    assert started.wait(timeout=2)
    manager.cancel(job.id)
    release.set()
    manager._threads[job.id].join(timeout=2)
    assert manager.get(job.id).status == "cancelled"


def test_config_paths_cannot_escape_project_root(tmp_path):
    manager = JobManager(tmp_path)
    with pytest.raises(ValueError, match="inside the project"):
        manager.resolve_config("../outside.yaml")
