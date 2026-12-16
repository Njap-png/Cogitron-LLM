"""Read-only detector for common UTF-8-as-Windows-1252 mojibake.

It measures reversible repair candidates in the existing processed corpus but
never rewrites data or checkpoints.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml
from datasets import load_from_disk


# Typical UTF-8 byte sequences decoded as Windows-1252/Latin-1.
SIGNATURES = (
    "â€", "â€™", "â€œ", "â€\x9d", "â€“", "â€”", "â€¦",
    "Ã©", "Ã¨", "Ã¡", "Ã¶", "Ã¼", "Â ", "ï»¿",
)


def repair_once(text: str) -> str | None:
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return None


def repair_repeated(text: str, max_passes: int = 2) -> tuple[str, int]:
    current = text
    passes = 0
    for _ in range(max_passes):
        candidate = repair_once(current)
        if candidate is None or candidate == current:
            break
        # Only accept a reversible transform that reduces known mojibake markers.
        before = sum(current.count(s) for s in SIGNATURES)
        after = sum(candidate.count(s) for s in SIGNATURES)
        if after >= before:
            break
        current = candidate
        passes += 1
    return current, passes


def audit_split(path: Path, column: str, sample_limit: int) -> dict:
    ds = load_from_disk(str(path))
    documents = []
    for row_index, row in enumerate(ds):
        value = row.get(column)
        if value is not None and str(value).strip():
            documents.append((row_index, str(value)))
    marker_counts = Counter()
    affected = []
    repairable = []
    for row_index, text in documents:
        found = {sig: text.count(sig) for sig in SIGNATURES if sig in text}
        marker_counts.update(found)
        if found and len(affected) < sample_limit:
            affected.append({
                "row_index": row_index,
                "markers": found,
                "text_excerpt": text[:1000],
            })
        fixed, passes = repair_repeated(text)
        if passes:
            before = sum(text.count(s) for s in SIGNATURES)
            after = sum(fixed.count(s) for s in SIGNATURES)
            repairable.append({
                "row_index": row_index,
                "passes": passes,
                "markers_before": before,
                "markers_after": after,
                "before_excerpt": text[:500],
                "after_excerpt": fixed[:500],
            })
    return {
        "rows": len(ds),
        "nonempty_documents": len(documents),
        "documents_with_known_mojibake": sum(
            any(sig in text for sig in SIGNATURES) for _, text in documents
        ),
        "marker_occurrences": dict(marker_counts),
        "documents_with_reversible_repair_candidate": len(repairable),
        "affected_samples": affected,
        "repair_candidate_samples": repairable[:sample_limit],
        "note": "Candidates are previews only. No source text was changed.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tinystories-t4-context256.yaml")
    parser.add_argument("--output", default="reports/story-corpus-quality/mojibake-audit.json")
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = cfg["data"]
    splits = {}
    for name, key in (("train", "train_path"), ("validation", "val_path"), ("test", "test_path")):
        path = Path(data[key])
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} split: {path}")
        splits[name] = audit_split(path, data.get("text_column", "text"), args.samples)

    report = {
        "config": args.config,
        "method": "known UTF-8/Windows-1252 mojibake marker detection plus strict reversible decode preview",
        "splits": splits,
        "safety": "Read-only. Never automatically rewrites corpus, tokenizer, checkpoints, or reports.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {
            "documents": split["nonempty_documents"],
            "affected": split["documents_with_known_mojibake"],
            "repair_candidates": split["documents_with_reversible_repair_candidate"],
        }
        for name, split in splits.items()
    }, indent=2))
    

if __name__ == "__main__":
    main()
