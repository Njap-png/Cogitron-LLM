"""Audit generated lexical examples and emit a stratified human-review sample."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")
EXPECTED_LICENSE = "CC-BY-4.0"
EXPECTED_ATTRIBUTION = {
    "nonkid": "Data: Nonkid (https://nonkid.com), CC BY 4.0",
    "open_english_wordnet": (
        "Open English WordNet, "
        "https://github.com/globalwordnet/english-wordnet, CC BY 4.0"
    ),
}
TASKS = {"definition", "usage", "synonym", "antonym"}


def _contains_word(text: str, word: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE))


def _definition_is_circular(row: dict[str, Any]) -> bool:
    """Conservative check: flag explicit self-definitions, not normal headwords."""
    word = str(row.get("word", "")).strip()
    response = str(row.get("response", "")).strip()
    if not word or not response:
        return False
    escaped = re.escape(word)
    patterns = (
        rf"^{escaped}\s+(?:means?|refers?\s+to)\s+{escaped}[.!?]?$",
        rf"^{escaped}\s+is\s+(?:the\s+)?{escaped}[.!?]?$",
        rf"^{escaped}\s*[:=]\s*{escaped}[.!?]?$",
    )
    return any(re.fullmatch(pattern, response, re.IGNORECASE) for pattern in patterns)


def _quality_flags(row: dict[str, Any]) -> list[str]:
    flags = []
    response = row.get("response", "")
    task = row.get("task")
    if not isinstance(response, str) or not response.strip():
        return ["empty_response"]
    response = response.strip()
    # Short relation answers are often valid abbreviations such as AA or MB.
    relation_terms = row.get("relation_terms")
    has_structured_relations = (
        task in {"synonym", "antonym"}
        and isinstance(relation_terms, list)
        and bool(relation_terms)
        and all(isinstance(term, str) and term.strip() for term in relation_terms)
    )
    if len(response) < 3 and not has_structured_relations:
        flags.append("very_short_response")
    if len(response) > 1200:
        flags.append("very_long_response")
    if task == "definition" and _definition_is_circular(row):
        flags.append("explicitly_circular_definition")
    if task == "usage":
        kind = row.get("usage_example_kind")
        inferred = "sentence" if response.endswith((".", "!", "?")) else "phrase_or_fragment"
        if kind not in {"sentence", "phrase_or_fragment"}:
            flags.append("usage_kind_missing_or_invalid")
        elif kind != inferred:
            flags.append("usage_kind_mismatch")
    if task in {"synonym", "antonym"}:
        raw_terms = row.get("relation_terms")
        if isinstance(raw_terms, list):
            terms = [
                " ".join(term.casefold().split())
                for term in raw_terms
                if isinstance(term, str) and term.strip()
            ]
        else:
            # Legacy fallback is ambiguous when a relation term contains a comma.
            terms = [
                " ".join(part.casefold().split())
                for part in response.split(",")
                if part.strip()
            ]
        if not terms:
            flags.append("empty_relation_list")
        if len(terms) != len(set(terms)):
            flags.append("duplicate_relation_terms")
        target = row.get("word")
        if isinstance(target, str) and " ".join(target.casefold().split()) in terms:
            flags.append("relation_contains_target_word")
        if not row.get("definition"):
            flags.append("relation_missing_sense_context")
    return flags


def audit_examples(
    input_dir: Path, output_dir: Path, sample_per_stratum: int = 40
) -> dict[str, Any]:
    if sample_per_stratum < 1:
        raise ValueError("sample_per_stratum must be at least 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    totals, by_split, by_task, by_source = Counter(), Counter(), Counter(), Counter()
    by_task_split, by_task_source, flags, usage_kinds = Counter(), Counter(), Counter(), Counter()
    flagged_rows, ids = 0, set()
    lemma_splits: dict[str, str] = {}
    samples: dict[tuple[str, str, str], list[tuple[int, str]]] = defaultdict(list)
    structural_errors = []
    flagged_review_rows = []

    for split in SPLITS:
        path = input_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                totals["rows"] += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    totals["malformed_json"] += 1
                    structural_errors.append(f"{path}:{line_no}: malformed JSON")
                    continue
                if not isinstance(row, dict):
                    totals["non_object_rows"] += 1
                    structural_errors.append(f"{path}:{line_no}: row is not an object")
                    continue

                required = ("example_id", "task", "prompt", "response", "word", "definition",
                            "source", "source_url", "license", "attribution", "split")
                missing = [key for key in required if not row.get(key)]
                if missing:
                    totals["missing_required_fields"] += 1
                    structural_errors.append(f"{path}:{line_no}: missing {','.join(missing)}")
                example_id = row.get("example_id")
                if isinstance(example_id, str):
                    if example_id in ids:
                        totals["duplicate_ids"] += 1
                        structural_errors.append(f"{path}:{line_no}: duplicate ID {example_id}")
                    ids.add(example_id)
                if row.get("split") != split:
                    totals["split_label_mismatches"] += 1
                    structural_errors.append(f"{path}:{line_no}: split label mismatch")
                if row.get("training_eligible") is not True:
                    totals["ineligible_rows"] += 1
                    structural_errors.append(f"{path}:{line_no}: not training eligible")
                source = row.get("source")
                if source not in EXPECTED_ATTRIBUTION:
                    totals["unapproved_sources"] += 1
                    structural_errors.append(f"{path}:{line_no}: unapproved source")
                else:
                    if row.get("license") != EXPECTED_LICENSE:
                        totals["license_mismatches"] += 1
                        structural_errors.append(f"{path}:{line_no}: licence mismatch")
                    if row.get("attribution") != EXPECTED_ATTRIBUTION[source]:
                        totals["attribution_mismatches"] += 1
                        structural_errors.append(f"{path}:{line_no}: attribution mismatch")
                task = row.get("task")
                if task not in TASKS:
                    totals["unknown_tasks"] += 1
                    structural_errors.append(f"{path}:{line_no}: unknown task {task}")
                if task in {"synonym", "antonym"} and not row.get("definition"):
                    totals["relation_missing_sense_context"] += 1
                    structural_errors.append(f"{path}:{line_no}: relation lacks sense context")
                if task == "usage":
                    usage_kinds[str(row.get("usage_example_kind", "missing"))] += 1
                word = row.get("word")
                if isinstance(word, str) and word.strip():
                    lemma = " ".join(word.casefold().split())
                    previous = lemma_splits.setdefault(lemma, split)
                    if previous != split:
                        totals["cross_split_lemmas"] += 1
                        structural_errors.append(f"{path}:{line_no}: lemma crosses splits: {word}")

                by_split[split] += 1
                by_task[str(task)] += 1
                by_source[str(source)] += 1
                by_task_split[f"{task}|{split}"] += 1
                by_task_source[f"{task}|{source}"] += 1
                row_flags = _quality_flags(row)
                if row_flags:
                    flagged_rows += 1
                for flag in row_flags:
                    flags[flag] += 1
                if row_flags:
                    flagged_review_rows.append(json.dumps(
                        {"flags": row_flags, "example": row},
                        ensure_ascii=False, sort_keys=True
                    ))
                stratum = (str(task), split, str(source))
                rank = int(hashlib.sha256(
                    str(example_id or f"{path}:{line_no}").encode()
                ).hexdigest()[:16], 16)
                serialized = json.dumps(
                    {"flags": row_flags, "example": row},
                    ensure_ascii=False, sort_keys=True
                )
                heap = samples[stratum]
                item = (-rank, serialized)
                if len(heap) < sample_per_stratum:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)

    sample_path = output_dir / "lexical_example_review_sample.jsonl"
    with sample_path.open("w", encoding="utf-8") as stream:
        for stratum in sorted(samples):
            for _, serialized in sorted(samples[stratum], key=lambda item: -item[0]):
                stream.write(serialized + "\n")

    flagged_sample_path = output_dir / "lexical_example_flagged_review.jsonl"
    with flagged_sample_path.open("w", encoding="utf-8") as stream:
        for serialized in flagged_review_rows:
            stream.write(serialized + "\n")

    report = {
        "status": "passed" if not structural_errors else "failed",
        "input_dir": str(input_dir), "total_examples": totals["rows"],
        "unique_ids": len(ids), "unique_lemmas": len(lemma_splits),
        "structural_counts": dict(sorted(totals.items())),
        "examples_by_split": dict(sorted(by_split.items())),
        "examples_by_task": dict(sorted(by_task.items())),
        "examples_by_source": dict(sorted(by_source.items())),
        "examples_by_task_and_split": dict(sorted(by_task_split.items())),
        "examples_by_task_and_source": dict(sorted(by_task_source.items())),
        "usage_example_kinds": dict(sorted(usage_kinds.items())),
        "heuristic_quality_flags": dict(sorted(flags.items())),
        "heuristic_flagged_rows": flagged_rows,
        "flagged_review_rows_file": str(flagged_sample_path),
        "flagged_review_rows_exported": len(flagged_review_rows),
        "review_sample_per_task_split_source_stratum": sample_per_stratum,
        "review_sample_strata": {"|".join(key): len(value) for key, value in sorted(samples.items())},
        "review_sample_file": str(sample_path),
        "structural_errors_preview": structural_errors[:100],
        "semantic_quality_note": (
            "Automated checks are review signals, not semantic validation. "
            "Usage source text is preserved verbatim and classified as a sentence or phrase/fragment; "
            "lack of exact lemma surface form or terminal punctuation is not automatically an error. "
            "Manually review grammaticality, sense fit, definition informativeness, and relation correctness."
        ),
    }
    (output_dir / "lexical_example_quality_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/lexical_examples_cc_by_4.0"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/language-knowledge"))
    parser.add_argument("--sample-per-stratum", type=int, default=40)
    args = parser.parse_args()
    report = audit_examples(args.input_dir, args.output_dir, args.sample_per_stratum)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
