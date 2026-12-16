from __future__ import annotations
import threading
import pytest
from cogitron.dashboard.jobs import JobBusyError, JobManager


def test_heavy_jobs_are_serialized_atomically(tmp_path):
    manager = JobManager(tmp_path)
    started, release = threading.Event(), threading.Event()
    def work(job):
        started.set()
        release.wait(timeout=3)
        return {"ok": True}
    first = manager.submit("pretrain", work)
    assert started.wait(timeout=2)
    with pytest.raises(JobBusyError, match="already"):
        manager.submit("evolve", lambda job: {})
    release.set()
    manager._threads[first.id].join(timeout=3)
    assert manager.get(first.id).status == "done"


def test_cancel_requested_before_worker_returns_is_preserved(tmp_path):
    manager = JobManager(tmp_path)
    started, release = threading.Event(), threading.Event()
    def work(job):
        started.set()
        release.wait(timeout=3)
        return {"finished": True}
    job = manager.submit("pretrain", work)
    assert started.wait(timeout=2)
    manager.cancel(job.id)
    release.set()
    manager._threads[job.id].join(timeout=3)
    assert manager.get(job.id).status == "cancelled"


def test_config_path_cannot_escape_project(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        JobManager(tmp_path).resolve_config("../outside.yaml")



def test_job_manager_records_worker_errors(tmp_path):
    manager = JobManager(tmp_path)

    def fail(job):
        raise RuntimeError("synthetic worker failure")

    job = manager.submit("benchmark", fail)
    manager._threads[job.id].join(timeout=3)

    assert job.status == "error"
    assert job.error == "synthetic worker failure"
    assert any("Traceback" in line for line in job.logs)
    manager.shutdown()


def test_job_manager_retains_only_recent_finished_jobs(tmp_path):
    manager = JobManager(tmp_path)
    for index in range(105):
        job = manager.submit("benchmark", lambda current: {"index": index})
        manager._threads[job.id].join(timeout=3)

    assert len(manager.list_jobs()) <= 100
    manager.shutdown()
