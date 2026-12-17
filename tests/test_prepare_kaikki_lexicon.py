import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_kaikki_lexicon import prepare_lexicon, quality_flags


def _row(word, pos, definition, *, source="wiktionary_kaikki", license_id="CC-BY-SA-4.0"):
    return {
        "id": f"{word}-{pos}-{len(definition)}",
        "word": word,
        "part_of_speech": pos,
        "definition": definition,
        "example": "A sample use.",
        "tags": ["countable"],
        "synonyms": ["associate"],
        "antonyms": [],
        "related_words": [],
        "source": source,
        "source_url": "https://kaikki.org/dictionary/English/",
        "license": license_id,
        "attribution": "Wiktionary contributors",
        "source_record_count": 1,
    }


def test_quality_flags_are_review_signals():
    row = _row("word", "noun", "TODO")
    assert "placeholder_definition" in quality_flags(row)
    row["definition"] = "A lexical item."
    assert quality_flags(row) == []


def test_organizes_senses_without_merging_meanings_or_provenance(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "organized.jsonl"
    report_path = tmp_path / "report.json"
    db = tmp_path / "work.sqlite3"
    rows = [
        _row("Bank", "noun", "A financial institution."),
        _row("bank", "noun", "The land beside a river."),
        _row("bank", "verb", "To rely on."),
        {
            **_row("bank", "noun", "A financial institution."),
            "word_variants": ["bank", "Bank", "BANK"],
            "definition_variants": [
                "A financial institution.", "A financial institution"
            ],
        },
        _row("bank", "noun", "A financial institution.", source="other_source"),
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = prepare_lexicon(source, output, report_path, db)
    groups = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["input_rows"] == 5
    # This report field counts preserved input records, not unique sense groups.
    assert report["senses_preserved"] == 5
    assert len(groups) == 3
    noun_groups = [g for g in groups if g["part_of_speech"] == "noun"
                   and g["source"] == "wiktionary_kaikki"]
    assert len(noun_groups) == 1
    assert noun_groups[0]["word_variants"] == ["BANK", "Bank", "bank"]
    financial_sense = next(
        sense for sense in noun_groups[0]["senses"]
        if sense["definition"] == "A financial institution."
    )
    assert financial_sense["definition_variants"] == [
        "A financial institution", "A financial institution."
    ]
    assert {s["definition"] for s in noun_groups[0]["senses"]} == {
        "A financial institution.", "The land beside a river."
    }
    assert all(g["training_eligible"] is False for g in groups)


def test_quality_flags_do_not_drop_rows(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "organized.jsonl"
    report_path = tmp_path / "report.json"
    db = tmp_path / "work.sqlite3"
    row = _row("odd", "noun", "TODO")
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = prepare_lexicon(source, output, report_path, db)
    groups = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["senses_preserved"] == 1
    assert groups[0]["senses"][0]["review_required"] is True
    assert groups[0]["senses"][0]["source_records"][0]["quality_flags"] == [
        "placeholder_definition"
    ]
