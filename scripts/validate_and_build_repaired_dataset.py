"""Validate all rows and optionally save a separate repaired dataset copy."""
from __future__ import annotations
import argparse\nimport hashlib\nimport json
from collections import Counter
from pathlib import Path
import yaml
from datasets import load_from_disk

REPLACEMENTS = (
    ("â€œ", "“"), ("â€™", "’"), ("â€“", "–"), ("â€”", "—"),
    ("â€¦", "…"), ("â€˜", "‘"), ("â€", "”"),
    ("Ã©", "é"), ("Ã¨", "è"), ("Ã¡", "á"), ("Ã¶", "ö"),
    ("Ã¼", "ü"), ("Â ", " "), ("ï»¿", ""),
)
MARKERS = tuple(old for old, _ in REPLACEMENTS)
MALFORMED = ("”˜",)

def repair_text(value: str) -> str:
    for old, new in REPLACEMENTS:
        value = value.replace(old, new)
    return value

def count_markers(value: str) -> int:
    return sum(value.count(marker) for marker in MARKERS)

def digest(values) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(value.encode("utf-8")); h.update(b"\\0")
    return h.hexdigest()

def process_split(source: Path, destination: Path, column: str,
                  build: bool, sample_limit: int) -> dict:
    ds = load_from_disk(str(source))
    if column not in ds.column_names:
        raise KeyError(f"{source}: missing column {column!r}")
    before_values, after_values = [], []
    occurrences = Counter()
    affected = changed = 0
    samples, residual, malformed = [], [], []
    for i, row in enumerate(ds):
        original = row[column]
        if not isinstance(original, str):
            raise TypeError(f"{source} row {i}: text value is not a string")
        fixed = repair_text(original)
        before_values.append(original)\n        after_values.append(fixed)
        if count_markers(original):
            affected += 1
            for marker in MARKERS:
                occurrences[marker] += original.count(marker)
        if fixed != original:
            changed += 1
            if len(samples) < sample_limit:
                samples.append({"row_index": i, "before": original[:500], "after": fixed[:500]})
        if count_markers(fixed):
            residual.append(i)
        if any(pattern in fixed for pattern in MALFORMED):
            malformed.append(i)
    if residual or malformed:
        raise ValueError(f"{source}: refusing build; residual markers={len(residual)}, malformed={len(malformed)}")
    result = {
        "source": str(source), "destination": str(destination) if build else None,
        "rows": len(ds), "documents_with_known_markers": affected,
        "documents_changed": changed, "marker_occurrences": dict(occurrences),
        "remaining_known_markers": 0, "known_malformed_artifacts": 0,
        "source_text_sha256": digest(before_values),
        "repaired_text_sha256": digest(after_values), "samples": samples,
    }
    if build:
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite: {destination}")
        repaired = ds.map(lambda row: {column: repair_text(row[column])},
                          desc=f"Repairing {source.name}")
        if len(repaired) != len(ds) or digest(repaired[column]) != result["repaired_text_sha256"]:
            raise AssertionError(f"{source}: in-memory verification failed")
        destination.parent.mkdir(parents=True, exist_ok=True)
        repaired.save_to_disk(str(destination))
        persisted = load_from_disk(str(destination))
        values = list(persisted[column])
        if len(persisted) != len(ds) or digest(values) != result["repaired_text_sha256"]:
            raise AssertionError(f"{destination}: persisted row/digest verification failed")
        if any(count_markers(v) or any(p in v for p in MALFORMED) for v in values):
            raise AssertionError(f"{destination}: residual corruption after reload")
        result["persisted_verification"] = "passed"
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/tinystories-t4-context256.yaml")
    p.add_argument("--output", default="reports/story-corpus-quality/full-repair-validation.json")
    p.add_argument("--destination-root", default="data/tinystories_mojibake_repaired")
    p.add_argument("--build", action="store_true")
    p.add_argument("--samples", type=int, default=30)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = cfg["data"]\n    root = Path(args.destination_root)
    specs = (("train", "train_path"), ("validation", "val_path"), ("test", "test_path"))
    splits = {}
    for name, key in specs:
        splits[name] = process_split(Path(data[key]), root / name,
            data.get("text_column", "text"), args.build, args.samples)
    report = {
        "source_config": args.config, "method": "exact allowlisted substitutions",
        "build_requested": args.build, "source_data_modified": False,
        "destination_root": str(root) if args.build else None,
        "splits": splits, "status": "passed",
        "safety": "Original data is read-only. New copies are separately saved and reloaded; row counts and text SHA-256 digests are checked. Tokenizer/checkpoints are untouched.",
    }
    out = Path(args.output)\n    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
    print(json.dumps({"status": "passed", "build": args.build, "source_data_modified": False,
        "splits":{k:{"rows":v["rows"],"affected":v["documents_with_known_markers"],
        "changed":v["documents_changed"],"remaining_markers":0,
        "persisted_verification":v.get("persisted_verification","not built")} for k,v in splits.items()},
        "report":str(out)}, indent=2))

if __name__ == "__main__":
    main()
