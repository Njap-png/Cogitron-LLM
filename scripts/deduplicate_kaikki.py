#!/usr/bin/env python3
"""Create a loss-minimizing, provenance-preserving deduplicated Kaikki shard.

The input is never modified. Records are grouped by case-insensitive word,
part of speech, and definition. All distinct spellings, definition forms,
examples, tags, and lexical relations are retained in the output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any


MERGED_FIELDS = {
    "word": "word_variants",
    "definition": "definition_variants",
    "example": "examples",
    "tags": "tags",
    "synonyms": "synonyms",
    "antonyms": "antonyms",
    "related_words": "related_words",
}
PROVENANCE_FIELDS = ("source", "source_url", "license", "attribution")


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalized_key(row: dict[str, Any]) -> str:
    parts = (
        str(row.get("word", "")).strip().casefold(),
        str(row.get("part_of_speech", "")).strip().casefold(),
        str(row.get("definition", "")).strip().casefold(),
        str(row.get("source", "")),
    )
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def values_for(field: str, value: Any) -> list[str]:
    if value is None:
        return []
    if field == "tags" and isinstance(value, str):
        values = value.split()
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    cleaned = {str(item).strip() for item in values if str(item).strip()}
    return sorted(cleaned, key=lambda item: (item.casefold(), item))


def preferred(values: list[tuple[str, int]]) -> str:
    # Highest frequency wins; ties are deterministic and case-insensitive.
    return sorted(values, key=lambda item: (-item[1], item[0].casefold(), item[0]))[0][0]


def build_deduplicated_shard(
    input_path: Path, output_path: Path, audit_path: Path, db_path: Path
) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    for path in (output_path, audit_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("""
        CREATE TABLE groups (
            group_id TEXT PRIMARY KEY,
            base_json TEXT NOT NULL,
            record_count INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE values_by_field (
            group_id TEXT NOT NULL,
            field TEXT NOT NULL,
            value TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (group_id, field, value)
        )
    """)

    input_count = 0
    invalid_lines = 0
    field_occurrences: Counter[str] = Counter()

    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("JSONL row is not an object")
                if not all(str(row.get(key, "")).strip() for key in
                           ("word", "part_of_speech", "definition", "source")):
                    raise ValueError("missing grouping/provenance field")
            except (json.JSONDecodeError, ValueError, TypeError):
                invalid_lines += 1
                continue

            input_count += 1
            group_id = normalized_key(row)
            encoded = canonical(row)
            existing = conn.execute(
                "SELECT base_json FROM groups WHERE group_id = ?", (group_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO groups VALUES (?, ?, 1)", (group_id, encoded)
                )
            else:
                conn.execute(
                    "UPDATE groups SET record_count = record_count + 1 "
                    "WHERE group_id = ?", (group_id,)
                )

            for field in PROVENANCE_FIELDS:
                value = row.get(field)
                if value is not None:
                    conn.execute(
                        """INSERT INTO values_by_field VALUES (?, ?, ?, 1)
                           ON CONFLICT(group_id, field, value)
                           DO UPDATE SET occurrences = occurrences + 1""",
                        (group_id, field, canonical(value)),
                    )

            for field in MERGED_FIELDS:
                for value in values_for(field, row.get(field)):
                    conn.execute(
                        """INSERT INTO values_by_field VALUES (?, ?, ?, 1)
                           ON CONFLICT(group_id, field, value)
                           DO UPDATE SET occurrences = occurrences + 1""",
                        (group_id, field, value),
                    )
                    field_occurrences[field] += 1

            if input_count % 100000 == 0:
                conn.commit()
                print(f"  {input_count:,} records processed", flush=True)

    conn.commit()

    # Refuse to merge groups whose licensing or attribution metadata conflicts.
    conflicts = conn.execute("""
        SELECT group_id, field, COUNT(*)
        FROM values_by_field
        WHERE field IN ('source', 'source_url', 'license', 'attribution')
        GROUP BY group_id, field
        HAVING COUNT(*) > 1
        LIMIT 10
    """).fetchall()
    if conflicts:
        conn.close()
        raise ValueError(
            "Conflicting source/licence/attribution metadata inside duplicate "
            f"groups; refusing unsafe merge. Examples: {conflicts}"
        )

    output_count = 0
    duplicate_groups = 0
    excess_records = 0
    merged_field_counts: Counter[str] = Counter()

    with output_path.open("w", encoding="utf-8") as output:
        cursor = conn.execute(
            "SELECT group_id, base_json, record_count FROM groups ORDER BY group_id"
        )
        for group_id, base_json, record_count in cursor:
            row = json.loads(base_json)
            if record_count > 1:
                duplicate_groups += 1
                excess_records += record_count - 1

            all_values: dict[str, list[tuple[str, int]]] = {}
            for field in (*PROVENANCE_FIELDS, *MERGED_FIELDS):
                rows = conn.execute(
                    """SELECT value, occurrences FROM values_by_field
                       WHERE group_id = ? AND field = ?
                       ORDER BY occurrences DESC, value""",
                    (group_id, field),
                ).fetchall()
                all_values[field] = [(value, count) for value, count in rows]

            for field in PROVENANCE_FIELDS:
                variants = all_values[field]
                if variants:
                    row[field] = json.loads(variants[0][0])

            for source_field, output_field in MERGED_FIELDS.items():
                variants = all_values[source_field]
                raw_values = [value for value, _ in variants]
                if source_field in ("word", "definition"):
                    row[source_field] = preferred(variants) if variants else row[source_field]
                    row[output_field] = raw_values
                elif source_field == "example":
                    row["examples"] = raw_values
                    row["example"] = preferred(variants) if variants else ""
                else:
                    row[output_field] = raw_values
                if len(raw_values) > 1:
                    merged_field_counts[output_field] += 1

            row["source_record_count"] = record_count
            row["id"] = hashlib.sha256(
                (group_id + "|kaikki-deduplicated-v1").encode("utf-8")
            ).hexdigest()[:20]
            output.write(canonical(row) + "\n")
            output_count += 1

    conn.close()
    audit = {
        "status": "passed",
        "input": str(input_path),
        "output": str(output_path),
        "input_records": input_count,
        "invalid_lines_skipped": invalid_lines,
        "output_records": output_count,
        "duplicate_groups_merged": duplicate_groups,
        "excess_records_collapsed": excess_records,
        "records_with_multiple_preserved_values_by_field": dict(merged_field_counts),
        "grouping": [
            "word (case-insensitive)",
            "part_of_speech (case-insensitive)",
            "definition (case-insensitive)",
            "source",
        ],
        "preservation": {
            "word_variants": "all distinct original spellings/capitalizations",
            "definition_variants": "all distinct original definition forms",
            "examples": "all distinct non-empty examples",
            "tags": "union of all distinct tags",
            "synonyms": "union of all distinct synonyms",
            "antonyms": "union of all distinct antonyms",
            "related_words": "union of all distinct related words",
            "provenance": "source, source_url, license and attribution checked for conflicts",
            "example_compatibility": "example retains the most frequent non-empty example",
            "source_record_count": "number of original records represented by each output row",
        },
        "original_input_modified": False,
        "training_eligible": False,
        "note": (
            "This is a derived research shard. Review Wiktionary share-alike "
            "obligations before combining or redistributing it."
        ),
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/language_knowledge/wiktionary_cc_by_sa_4.0.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/language_knowledge/wiktionary_cc_by_sa_4.0_deduplicated.jsonl"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("reports/language-knowledge/kaikki_deduplication_audit.json"),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("/tmp/cogitron_kaikki_dedup.sqlite3"),
    )
    args = parser.parse_args()
    result = build_deduplicated_shard(
        args.input, args.output, args.audit, args.database
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
