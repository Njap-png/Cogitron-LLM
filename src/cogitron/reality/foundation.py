"""Sourced, time-aware claims for Cogitron's Reality Foundation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable


_ALLOWED_RELATIONS = {
    "is_a", "has_property", "causes", "correlates_with", "part_of",
    "located_in", "before", "after", "greater_than", "less_than",
    "conserves", "interacts_with", "supports", "contradicts",
}


@dataclass(frozen=True)
class RealityClaim:
    """A sourced proposition with explicit uncertainty and validity period."""

    subject: str
    predicate: str
    object: str
    domain: str
    source: str
    confidence: float = 1.0
    relation_type: str = "has_property"
    valid_from: str | None = None
    valid_to: str | None = None
    evidence_note: str = ""

    def __post_init__(self) -> None:
        for field_name in ("subject", "predicate", "object", "domain", "source"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.relation_type not in _ALLOWED_RELATIONS:
            raise ValueError(f"unsupported relation_type: {self.relation_type}")
        start = _parse_date(self.valid_from, "valid_from")
        end = _parse_date(self.valid_to, "valid_to")
        if start and end and start > end:
            raise ValueError("valid_from must not be later than valid_to")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "RealityClaim":
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class RealityConflict:
    """Two incompatible claims whose validity periods overlap."""

    first: RealityClaim
    second: RealityClaim
    reason: str = "same subject and predicate, different objects"


def _parse_date(value: str | None, field_name: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an ISO date (YYYY-MM-DD)") from exc


def _periods_overlap(left: RealityClaim, right: RealityClaim) -> bool:
    left_start = _parse_date(left.valid_from, "valid_from") or date.min
    left_end = _parse_date(left.valid_to, "valid_to") or date.max
    right_start = _parse_date(right.valid_from, "valid_from") or date.min
    right_end = _parse_date(right.valid_to, "valid_to") or date.max
    return left_start <= right_end and right_start <= left_end


class RealityStore:
    """Small JSONL-backed claim store with conservative conflict detection."""

    def __init__(self, claims: Iterable[RealityClaim] = ()) -> None:
        self._claims = list(claims)

    @property
    def claims(self) -> tuple[RealityClaim, ...]:
        return tuple(self._claims)

    def add(self, claim: RealityClaim) -> None:
        if not isinstance(claim, RealityClaim):
            raise TypeError("claim must be a RealityClaim")
        self._claims.append(claim)

    def query(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        domain: str | None = None,
    ) -> list[RealityClaim]:
        return [
            claim for claim in self._claims
            if (subject is None or claim.subject == subject)
            and (predicate is None or claim.predicate == predicate)
            and (domain is None or claim.domain == domain)
        ]

    def conflicts(self) -> list[RealityConflict]:
        """Return possible contradictions; never pick a winner automatically."""
        found: list[RealityConflict] = []
        for index, first in enumerate(self._claims):
            for second in self._claims[index + 1:]:
                if (
                    first.subject == second.subject
                    and first.predicate == second.predicate
                    and first.object != second.object
                    and _periods_overlap(first, second)
                ):
                    found.append(RealityConflict(first=first, second=second))
        return found

    def save_jsonl(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            for claim in self._claims:
                stream.write(json.dumps(claim.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "RealityStore":
        claims = []
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("each JSONL row must be an object")
                    claims.append(RealityClaim.from_dict(payload))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid reality claim on line {line_number}: {exc}") from exc
        return cls(claims)
