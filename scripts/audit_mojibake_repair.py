"""Read-only audit of conservative, exact mojibake substitutions.

This script previews targeted punctuation/Latin-character repairs. It never
rewrites source datasets or checkpoints.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml
from datasets import load_from_disk

# Exact known UTF-8-as-Windows-1252 sequences found by audit_mojibake.py.
# Longer keys must be applied first (notably opening quotes before â€).
TARGETED_REPLACEMENTS = (
    ("â€\x9d", "”"),
    ("â€œ", "“"),
    ("â€™", "’"),
    ("â€", "”"),
    ("â€“", "–"),
    ("â€”", "—"),
    ("â€¦", "…"),
    ("Ã©", "é"),
    ("Ã¨", "è"),
    ("Ã¡", "á"),
    ("Ã¶", "ö"),
    ("Ã¼", "ü"),
    ("Â ", " "),
    ("ï»¿", ""),
)
MARKERS = tuple(key for key, _ in TARGETED_REPLACEMENTS)


def targeted_repair(text: str) -> str:
    """Apply only enumerated substitutions; leave all other text untouched."""
    repaired = text
    for bad, good in TARGETED_REPLACEMENTS:
        repaired = repaired.replace(bad, good)
    return repaired


def marker_count(text: str) -> int:
    return sum(text.count(marker) for marker in MARKERS)


def audit_split(path: Path, column: str, sample_limit: int) -> dict:
    dataset = load_from_disk(str(path))
    affected = 0
    candidate_count = 0
    unresolved_count = 0
    occurrences: Counter[str] = Counter()
    samples = []

    for row_index, row in enumerate(dataset):
        value = row.get(column)
        if value is None:
            continue
        original = str(value)
        before = marker_count(original)
        if before == 0:
            continue

        affected += 1
        for bad, _ in TARGETED_REPLACEMENTS:
            count = original.count(bad)
            if count:
                occurrences[bad] += count

        repaired = targeted_repair(original)
        after = marker_count(repaired)
        if after < before:
            candidate_count += 1
        if after:
            unresolved_count += 1

        if len(samples) < sample_limit:
            samples.append({
                "row_index": row_index,
                "markers_before": before,
                "markers_after": after,
                "targeted_candidate": after < before,
                "before_excerpt": original[:700],
                "after_excerpt": repaired[:700],
            })

    return {
        "rows": len(dataset),
        "documents_with_known_markers": affected,
        "documents_improved_by_exact_substitutions": candidate_count,
        "documents_with_markers_remaining_after_preview": unresolved_count,
        "marker_occurrences": dict(occurrences),
        "samples": samples,
        "note": "Preview only. No dataset rows or source files were modified.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tinystories-t4-context256.yaml")
    parser.add_argument("--output", default="reports/story-corpus-quality/targeted-repair-audit.json")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = cfg["data"]
    split_specs = (
        ("train", "train_path"),
        ("validation", "val_path"),
        ("test", "test_path"),
    )
    splits = {}
    for name, key in split_specs:
        path = Path(data[key])
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} split: {path}")
        splits[name] = audit_split(
            path, data.get("text_column", "text"), args.samples
        )

    report = {
        "config": args.config,
        "method": "exact allowlisted substitutions; no general-purpose decoding",
        "splits": splits,
        "safety": (
            "Read-only preview. This report does not modify datasets, tokenizer, "
            "checkpoints, or evaluation artifacts."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        name: {
            "documents": split["rows"],
            "affected": split["documents_with_known_markers"],
            "improved_by_targeted_substitutions":
                split["documents_improved_by_exact_substitutions"],
            "still_with_markers":
                split["documents_with_markers_remaining_after_preview"],
        }
        for name, split in splits.items()
    }, indent=2))


if __name__ == "__main__":
    main()
