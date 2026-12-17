"""Generate provenance-preserving lexical examples from approved CC BY 4.0 sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED = {
    "nonkid": "Data: Nonkid (https://nonkid.com), CC BY 4.0",
    "open_english_wordnet": "Open English WordNet, https://github.com/globalwordnet/english-wordnet, CC BY 4.0",
}
LICENSE = "CC-BY-4.0"


def split_for_word(word: str) -> str:
    normalized = " ".join(word.casefold().split())
    bucket = int(hashlib.sha256(normalized.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def clean_list(value: Any) -> list[str]:
    values = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    cleaned = {v.strip() for v in values if isinstance(v, str) and v.strip()}
    return sorted(cleaned, key=lambda v: (v.casefold(), v))


def clean_relation_terms(value: Any) -> list[str]:
    """Deduplicate relation terms case-insensitively without splitting punctuation."""
    terms = clean_list(value)
    unique: dict[str, str] = {}
    for term in terms:
        key = " ".join(term.casefold().split())
        unique.setdefault(key, term)
    return list(unique.values())


def _usage_kind(example: str) -> str:
    """Describe source form without pretending every example is a sentence."""
    return "sentence" if example.rstrip().endswith((".", "!", "?")) else "phrase_or_fragment"


def make_examples(row: dict[str, Any]) -> list[dict[str, Any]]:
    word, definition = row.get("word"), row.get("definition")
    if not isinstance(word, str) or not word.strip():
        return []
    if not isinstance(definition, str) or len(definition.strip()) < 3:
        return []
    word, definition = word.strip(), definition.strip()
    examples = clean_list(row.get("examples"))
    if not examples and isinstance(row.get("example"), str):
        examples = clean_list(row["example"])

    candidates = [
        ("definition", f"What does the word '{word}' mean?", definition, None),
    ]
    # WordNet examples can be fragments, inflected forms, or sentences. Preserve
    # source wording and label the form rather than requiring an exact lemma match.
    candidates.extend(
        ("usage", f"What source example illustrates the use of '{word}'?", item, _usage_kind(item))
        for item in examples
    )
    synonyms = clean_relation_terms(row.get("synonyms"))
    antonyms = clean_relation_terms(row.get("antonyms"))
    if synonyms:
        candidates.append((
            "synonym", f"Give synonyms for '{word}' in the sense: {definition}",
            ", ".join(synonyms), None,
        ))
    if antonyms:
        candidates.append((
            "antonym", f"Give antonyms for '{word}' in the sense: {definition}",
            ", ".join(antonyms), None,
        ))

    output = []
    for task, prompt, response, usage_kind in candidates:
        identity = "\x1f".join((str(row.get("source")), str(row.get("id")), task, prompt, response))
        item = {
            "example_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
            "task": task, "prompt": prompt, "response": response, "word": word,
            "part_of_speech": str(row.get("part_of_speech") or "unknown"),
            "definition": definition, "source": row["source"],
            "source_record_id": row.get("id"), "source_url": row["source_url"],
            "license": row["license"], "attribution": row["attribution"],
            "split": split_for_word(word), "training_eligible": True,
        }
        if usage_kind is not None:
            item["usage_example_kind"] = usage_kind
        if task == "synonym":
            item["relation_terms"] = synonyms
        elif task == "antonym":
            item["relation_terms"] = antonyms
        output.append(item)
    return output


def generate_examples(inputs: list[Path], output_dir: Path, max_records: int | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: output_dir / f"{s}.jsonl" for s in ("train", "validation", "test")}
    handles = {s: p.open("w", encoding="utf-8") for s, p in paths.items()}
    counts, tasks, sources, rejected, seen = Counter(), Counter(), Counter(), Counter(), set()
    scanned = 0
    try:
        for input_path in inputs:
            if not input_path.is_file():
                raise FileNotFoundError(input_path)
            with input_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if max_records is not None and scanned >= max_records:
                        break
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        rejected["malformed_json"] += 1
                        continue
                    if not isinstance(row, dict):
                        rejected["non_object"] += 1
                        continue
                    scanned += 1
                    source = row.get("source")
                    if source not in ALLOWED:
                        rejected["source_not_allowlisted"] += 1
                        continue
                    if row.get("license") != LICENSE:
                        rejected["license_not_allowlisted"] += 1
                        continue
                    if row.get("attribution") != ALLOWED[source]:
                        rejected["unexpected_attribution"] += 1
                        continue
                    if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("source_url", "attribution")):
                        rejected["missing_provenance"] += 1
                        continue
                    if row.get("training_eligible") is False:
                        rejected["source_marked_ineligible"] += 1
                        continue
                    examples = make_examples(row)
                    if not examples:
                        rejected["no_usable_definition"] += 1
                    for item in examples:
                        if item["example_id"] in seen:
                            rejected["duplicate_example"] += 1
                            continue
                        seen.add(item["example_id"])
                        handles[item["split"]].write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                        counts[item["split"]] += 1
                        tasks[item["task"]] += 1
                        sources[source] += 1
            if max_records is not None and scanned >= max_records:
                break
    finally:
        for handle in handles.values():
            handle.close()
    report = {
        "status": "passed", "input_files": [str(p) for p in inputs],
        "input_records_scanned": scanned, "examples_by_split": dict(sorted(counts.items())),
        "examples_by_task": dict(sorted(tasks.items())), "examples_by_source": dict(sorted(sources.items())),
        "rejections": dict(sorted(rejected.items())), "unique_examples": len(seen),
        "split_policy": "deterministic SHA-256 split by normalized casefolded lemma; 90/5/5",
        "usage_policy": "Preserve source examples verbatim; label sentence versus phrase_or_fragment; do not require exact lemma surface form.",
        "allowed_sources": ALLOWED,
        "excluded_sources": {"wiktionary_kaikki": "CC BY-SA/GFDL review pending", "datamuse_api": "not training eligible"},
        "tiny_stories_modified": False, "existing_checkpoints_modified": False, "training_started": False,
    }
    (output_dir / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nonkid", type=Path, default=Path("data/language_knowledge/nonkid_cc_by_4.0.jsonl"))
    parser.add_argument("--wordnet", type=Path, default=Path("data/language_knowledge/open_english_wordnet_cc_by_4.0.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/lexical_examples_cc_by_4.0"))
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()
    report = generate_examples([args.nonkid, args.wordnet], args.output_dir, args.max_records)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
