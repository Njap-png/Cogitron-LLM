"""Shared exception types for long-running Cogitron jobs."""

from __future__ import annotations


class StopRequested(Exception):
    """Raised by a training loop when a user requests cancellation."""

    def __init__(self, message: str = "job cancelled by user") -> None:
        super().__init__(message)
