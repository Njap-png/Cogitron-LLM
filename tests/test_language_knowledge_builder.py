import sys
from pathlib import Path

# The repository keeps executable scripts outside the installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from scripts.build_language_knowledge import (
    clean,
    make_record,
    read_kaikki,
    read_nonkid,
)


def test_clean_handles_lists_and_whitespace():
    assert clean(["one", "two"]) == "one two"
    assert clean("  one\n two ") == "one two"


def test_record_has_stable_provenance():
    row = make_record(
        "brave", "adj", "Ready to face danger.", "", "nonkid",
        "CC-BY-4.0", "credit", "https://example.org",
    )
    assert row["license"] == "CC-BY-4.0"
    assert row["id"] == make_record(
        "brave", "adj", "Ready to face danger.", "", "nonkid",
        "CC-BY-4.0", "credit", "https://example.org",
    )["id"]


def test_nonkid_csv_mapping(tmp_path):
    path = tmp_path / "words.csv"
    path.write_text(
        "rank,word,parts_of_speech,short_definition,main_meaning,example,url\n"
        "1,brave,adjective,Ready to face danger.,courage,The brave child helped.,https://example.org/brave\n",
        encoding="utf-8",
    )
    rows = list(read_nonkid(path))
    assert len(rows) == 1
    assert rows[0]["rank"] == 1
    assert rows[0]["difficulty"] == "common"


def test_kaikki_extracts_senses_and_filters_language(tmp_path):
    path = tmp_path / "dump.jsonl"
    items = [
        {
            "lang_code": "fr",
            "word": "bonjour",
            "senses": [{"glosses": ["hello"]}],
        },
        {
            "lang_code": "en",
            "word": "bright",
            "pos": "adj",
            "senses": [
                {
                    "glosses": ["Giving out much light."],
                    "examples": [{"text": "A bright morning."}],
                    "synonyms": [{"word": "shining"}],
                }
            ],
        },
    ]
    path.write_text("\n".join(json.dumps(item) for item in items), encoding="utf-8")
    rows = list(read_kaikki(path))
    assert len(rows) == 1
    assert rows[0]["example"] == "A bright morning."
    assert rows[0]["synonyms"] == ["shining"]


def test_wordnet_plus_url_uses_official_filename():
    from scripts.build_language_knowledge import WORDNET_URL

    version = "2025+".replace("+", "-plus")
    assert WORDNET_URL.format(version=version) == (
        "https://en-word.net/static/english-wordnet-2025-plus.xml.gz"
    )
