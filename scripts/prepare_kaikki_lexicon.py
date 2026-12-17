"""Audit Kaikki lexical rows and organize them into provenance-safe sense groups.

This is a review-oriented derivative: it never silently drops a valid input row,
never merges different definitions/POS/source/licence boundaries, and does not
change model-training eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

PLACEHOLDERS = {"", "n/a", "na", "none", "unknown", "todo", "definition needed"}
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD_MAX = 100
DEFINITION_MAX = 2000


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def quality_flags(row: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    word = row.get("word")
    pos = row.get("part_of_speech")
    definition = row.get("definition")
    if not isinstance(word, str) or not word.strip():
        flags.append("missing_word")
    elif len(word.strip()) > WORD_MAX:
        flags.append("word_too_long")
    if not isinstance(pos, str) or not pos.strip():
        flags.append("missing_part_of_speech")
    if not isinstance(definition, str) or not definition.strip():
        flags.append("missing_definition")
    else:
        text = definition.strip()
        if len(text) > DEFINITION_MAX:
            flags.append("definition_too_long")
        if text.casefold() in PLACEHOLDERS:
            flags.append("placeholder_definition")
        if CONTROL_RE.search(text):
            flags.append("control_characters")
        if len(text) < 3:
            flags.append("very_short_definition")
    for field in ("source", "license", "attribution", "source_url"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            flags.append(f"missing_{field}")
    for field in ("tags", "word_variants", "definition_variants", "examples",
                  "synonyms", "antonyms", "related_words"):
        value = row.get(field)
        if value is not None and not isinstance(value, (str, list)):
            flags.append(f"invalid_{field}_type")
    return sorted(set(flags))


def prepare_lexicon(input_path: Path, output_path: Path, report_path: Path,
                    database_path: Path) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    for path in (output_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.unlink(missing_ok=True)
    db = sqlite3.connect(database_path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript("""
      CREATE TABLE entries (
        group_id TEXT PRIMARY KEY,
        word TEXT NOT NULL,
        pos TEXT NOT NULL,
        source TEXT NOT NULL,
        license TEXT NOT NULL,
        provenance TEXT NOT NULL
      );
      CREATE TABLE senses (
        row_id INTEGER PRIMARY KEY,
        group_id TEXT NOT NULL,
        definition_key TEXT NOT NULL,
        payload TEXT NOT NULL,
        flags TEXT NOT NULL
      );
      CREATE INDEX senses_group_idx ON senses(group_id, row_id);
    """)
    input_rows = malformed = 0
    flag_counts: Counter[str] = Counter()
    flagged_examples: dict[str, list[dict[str, str]]] = {}
    with input_path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("row is not an object")
            except (json.JSONDecodeError, TypeError):
                malformed += 1
                continue
            input_rows += 1
            flags = quality_flags(row)
            flag_counts.update(flags)
            for flag in flags:
                samples = flagged_examples.setdefault(flag, [])
                if len(samples) < 5:
                    samples.append({"line": str(line_no), "word": str(row.get("word", ""))[:100],
                                    "definition": str(row.get("definition", ""))[:180]})
            word = str(row.get("word", "")).strip()
            pos = str(row.get("part_of_speech", "")).strip()
            source = str(row.get("source", "")).strip()
            license_id = str(row.get("license", "")).strip()
            # Keep source URL and attribution boundaries explicit as well.
            provenance = canonical({k: row.get(k) for k in
                                     ("source_url", "attribution", "license", "source")})
            group_key = f"{word.casefold()}\x1f{pos.casefold()}\x1f{source}\x1f{license_id}\x1f{provenance}"
            group_id = hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:24]
            db.execute("INSERT OR IGNORE INTO entries VALUES (?, ?, ?, ?, ?, ?)",
                       (group_id, word, pos, source, license_id, provenance))
            definition = str(row.get("definition", "")).strip()
            definition_key = definition.casefold()
            db.execute("INSERT INTO senses(group_id, definition_key, payload, flags) VALUES (?, ?, ?, ?)",
                       (group_id, definition_key, canonical(row), canonical(flags)))
            if input_rows % 100000 == 0:
                db.commit()
                print(f"  audited {input_rows:,} rows", flush=True)
    db.commit()

    grouped_count = 0
    review_senses = 0
    duplicate_sense_rows = 0
    with output_path.open("w", encoding="utf-8") as out:
        for (group_id, word, pos, source, license_id, provenance) in db.execute(
            "SELECT group_id, word, pos, source, license, provenance FROM entries ORDER BY group_id"
        ):
            senses: list[dict[str, Any]] = []
            # Preserve every source row; repeated equivalent definitions are
            # represented as source_records within one sense, not discarded.
            current_key = None
            current: dict[str, Any] | None = None
            for payload, flags_json in db.execute(
                "SELECT payload, flags FROM senses WHERE group_id = ? ORDER BY definition_key, row_id",
                (group_id,),
            ):
                row = json.loads(payload)
                flags = json.loads(flags_json)
                key = str(row.get("definition", "")).strip().casefold()
                if current is None or key != current_key:
                    current = {
                        "definition": row.get("definition", ""),
                        "definition_variants": [],
                        "examples": [],
                        "tags": [],
                        "synonyms": [],
                        "antonyms": [],
                        "related_words": [],
                        "source_records": [],
                        "quality_flags": [],
                    }
                    senses.append(current)
                    current_key = key
                definition_values = row.get("definition_variants", [])
                if isinstance(definition_values, str):
                    definition_values = [definition_values]
                if not isinstance(definition_values, list):
                    definition_values = []
                definition_values = [row.get("definition", ""), *definition_values]
                for definition_value in definition_values:
                    if (
                        isinstance(definition_value, str)
                        and definition_value.strip()
                        and definition_value not in current["definition_variants"]
                    ):
                        current["definition_variants"].append(definition_value)
                for field in ("examples", "tags", "synonyms", "antonyms", "related_words"):
                    vals = row.get(field, [])
                    if field == "examples" and not vals and row.get("example"):
                        vals = [row["example"]]
                    if isinstance(vals, str):
                        vals = vals.split() if field == "tags" else [vals]
                    if isinstance(vals, list):
                        current[field].extend(str(v) for v in vals if str(v).strip())
                current["source_records"].append({
                    "id": row.get("id"),
                    "source_record_count": row.get("source_record_count", 1),
                    "quality_flags": flags,
                })
                current["quality_flags"] = sorted(set(current["quality_flags"]) | set(flags))
                if flags:
                    review_senses += 1
            for sense in senses:
                for field in ("definition_variants", "examples", "tags", "synonyms",
                              "antonyms", "related_words"):
                    sense[field] = sorted(set(sense[field]), key=lambda x: (x.casefold(), x))
                sense["review_required"] = bool(sense["quality_flags"])
                sense["source_record_count"] = sum(
                    int(item.get("source_record_count") or 1) for item in sense["source_records"]
                )
                duplicate_sense_rows += max(0, len(sense["source_records"]) - 1)
            word_variant_values = {word}
            for (payload,) in db.execute(
                "SELECT payload FROM senses WHERE group_id=?", (group_id,)
            ):
                source_row = json.loads(payload)
                word_variant_values.add(str(source_row.get("word", word)))
                existing_variants = source_row.get("word_variants", [])
                if isinstance(existing_variants, str):
                    existing_variants = [existing_variants]
                if isinstance(existing_variants, list):
                    word_variant_values.update(
                        value for value in existing_variants
                        if isinstance(value, str) and value.strip()
                    )
            word_variants = sorted(word_variant_values, key=lambda x: (x.casefold(), x))
            out.write(canonical({
                "id": group_id,
                "word": word,
                "word_variants": word_variants,
                "part_of_speech": pos,
                "source": source,
                "license": license_id,
                "provenance": json.loads(provenance),
                "senses": senses,
                "sense_count": len(senses),
                "review_required": any(s["review_required"] for s in senses),
                "training_eligible": False,
            }) + "\n")
            grouped_count += 1
    db.close()
    report = {
        "status": "passed",
        "input": str(input_path),
        "output": str(output_path),
        "input_rows": input_rows,
        "malformed_lines_skipped": malformed,
        "organized_lemma_pos_groups": grouped_count,
        "senses_preserved": input_rows - malformed,
        "duplicate_definition_rows_grouped_not_discarded": duplicate_sense_rows,
        "senses_with_quality_flags": review_senses,
        "quality_flag_counts": dict(sorted(flag_counts.items())),
        "quality_flag_samples": flagged_examples,
        "source_modified": False,
        "training_eligible": False,
        "policy": "Flags are review signals, not automatic deletions or proof of incorrectness.",
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
        default=Path("data/language_knowledge/wiktionary_cc_by_sa_4.0_deduplicated.jsonl"))
    parser.add_argument("--output", type=Path,
        default=Path("data/language_knowledge/wiktionary_organized_senses_research.jsonl"))
    parser.add_argument("--report", type=Path,
        default=Path("reports/language-knowledge/kaikki_lexical_quality_report.json"))
    parser.add_argument("--database", type=Path,
        default=Path("/tmp/cogitron_kaikki_quality.sqlite3"))
    args = parser.parse_args()
    result = prepare_lexicon(args.input, args.output, args.report, args.database)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
