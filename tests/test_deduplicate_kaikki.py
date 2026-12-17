import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.deduplicate_kaikki import build_deduplicated_shard


def _row(word, definition, example="", tags="", synonyms=None):
    return {
        "id": f"source-{word}-{len(example)}",
        "word": word,
        "part_of_speech": "name",
        "definition": definition,
        "example": example,
        "tags": tags,
        "synonyms": synonyms or [],
        "antonyms": [],
        "related_words": [],
        "source": "wiktionary_kaikki",
        "source_url": "https://kaikki.org/dictionary/English/",
        "license": "CC-BY-SA-4.0; GFDL may also apply",
        "attribution": "Wiktionary contributors via Kaikki.org",
    }


def test_merges_duplicate_records_without_losing_variants_or_metadata(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "deduplicated.jsonl"
    audit = tmp_path / "audit.json"
    database = tmp_path / "work.sqlite3"
    rows = [
        _row("Newport", "A locale in the United States:", "Example A", "countable", ["Newportshire"]),
        _row("NEWPORT", "a locale in the United States:", "Example B", "historical", ["Newportshire", "Newport town"]),
        _row("Newport", "A locale in the United States:", "", "countable", []),
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = build_deduplicated_shard(source, output, audit, database)
    merged = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert result["input_records"] == 3
    assert result["output_records"] == 1
    assert result["duplicate_groups_merged"] == 1
    assert result["excess_records_collapsed"] == 2
    row = merged[0]
    assert set(row["word_variants"]) == {"Newport", "NEWPORT"}
    assert set(row["definition_variants"]) == {
        "A locale in the United States:",
        "a locale in the United States:",
    }
    assert set(row["examples"]) == {"Example A", "Example B"}
    assert set(row["tags"]) == {"countable", "historical"}
    assert set(row["synonyms"]) == {"Newportshire", "Newport town"}
    assert row["source_record_count"] == 3
    assert row["source"] == "wiktionary_kaikki"
    assert row["license"] == "CC-BY-SA-4.0; GFDL may also apply"
    assert row["example"] in {"Example A", "Example B"}
    assert result["original_input_modified"] is False


def test_keeps_different_definitions_and_parts_of_speech_separate(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "deduplicated.jsonl"
    audit = tmp_path / "audit.json"
    database = tmp_path / "work.sqlite3"
    rows = [
        _row("bank", "A financial institution."),
        _row("bank", "The land beside a river."),
        {**_row("bank", "A financial institution."), "part_of_speech": "verb"},
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = build_deduplicated_shard(source, output, audit, database)
    merged = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert result["input_records"] == 3
    assert result["output_records"] == 3
    assert len({row["id"] for row in merged}) == 3


def test_refuses_conflicting_provenance_within_a_group(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "deduplicated.jsonl"
    audit = tmp_path / "audit.json"
    database = tmp_path / "work.sqlite3"
    first = _row("Newport", "A locale.")
    second = {**first, "license": "Different licence"}
    source.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )

    import pytest

    with pytest.raises(ValueError, match="Conflicting source/licence/attribution"):
        build_deduplicated_shard(source, output, audit, database)
