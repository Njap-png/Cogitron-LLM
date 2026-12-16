"""Lightweight corpus quality checks."""
from __future__ import annotations
import math
from typing import Any, Sequence


def audit_texts(texts: Sequence[str], *, min_doc_chars: int = 20,
                max_duplicate_ratio: float = 0.25, source: str | None = None) -> dict[str, Any]:
    if min_doc_chars < 1:
        raise ValueError("min_doc_chars must be at least 1")
    if not 0 <= max_duplicate_ratio <= 1:
        raise ValueError("max_duplicate_ratio must be between 0 and 1")
    raw = [str(x) for x in texts]
    nonempty = [x.strip() for x in raw if x.strip()]
    unique = set(" ".join(x.split()) for x in nonempty)
    lengths = sorted(map(len, nonempty))
    duplicates = len(nonempty) - len(unique)
    ratio = duplicates / len(nonempty) if nonempty else 0.0
    short = sum(x < min_doc_chars for x in lengths)
    def pct(p: float) -> int:
        return lengths[min(len(lengths)-1, math.ceil(p*len(lengths))-1)] if lengths else 0
    blockers, warnings = [], []
    if len(unique) < 3:
        blockers.append(
            "At least three unique non-empty documents are required for "
            "train/validation/test splits."
        )
    if len(raw) > len(nonempty):
        warnings.append(f"{len(raw) - len(nonempty)} empty document(s) found.")
    if ratio > max_duplicate_ratio:
        warnings.append(f"Duplicate ratio {ratio:.1%} exceeds {max_duplicate_ratio:.1%}.")
    if nonempty and short / len(nonempty) > 0.5:
        warnings.append("More than half of documents are shorter than the minimum length.")
    return {"source": source, "status": "fail" if blockers else ("warn" if warnings else "pass"),
        "minimum_unique_documents": 3,
        "documents": len(raw), "nonempty_documents": len(nonempty), "unique_documents": len(unique),
        "duplicate_documents": duplicates, "duplicate_ratio": ratio,
        "empty_documents": len(raw)-len(nonempty), "short_documents": short,
        "characters": sum(lengths), "document_characters": {"min": lengths[0] if lengths else 0,
        "median": pct(.5), "p90": pct(.9), "max": lengths[-1] if lengths else 0},
        "blockers": blockers, "warnings": warnings,
        "recommendation": "Do not train until blockers are fixed." if blockers else
        "Review warnings, confirm dataset licensing, and retain a separate held-out test set."}
