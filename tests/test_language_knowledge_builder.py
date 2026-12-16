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


import gzip

from scripts.build_language_knowledge import read_open_english_wordnet


def test_wordnet_reads_sense_examples_and_deduplicates_synset_lemmas(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <LexicalResource xmlns:dc="https://globalwordnet.github.io/schemas/dc/">
      <Lexicon id="oewn" label="Open English WordNet" language="en"
        email="test@example.org" license="CC BY 4.0" version="2025+">
        <LexicalEntry id="bright">
          <Lemma writtenForm="bright" partOfSpeech="a"/>
          <Sense id="bright-1" synset="syn-bright">
            <Example>A bright morning.</Example>
            <SenseRelation relType="antonym" target="dim-1"/>
          </Sense>
        </LexicalEntry>
        <LexicalEntry id="brilliant">
          <Lemma writtenForm="brilliant" partOfSpeech="a"/>
          <Sense id="brilliant-1" synset="syn-bright"/>
        </LexicalEntry>
        <LexicalEntry id="dim">
          <Lemma writtenForm="dim" partOfSpeech="a"/>
          <Sense id="dim-1" synset="syn-dim"/>
        </LexicalEntry>
        <Synset id="syn-bright" ili="i1" partOfSpeech="a">
          <Definition language="en">Giving out much light.</Definition>
        </Synset>
        <Synset id="syn-dim" ili="i2" partOfSpeech="a">
          <Definition language="en">Lacking brightness.</Definition>
        </Synset>
      </Lexicon>
    </LexicalResource>"""
    path = tmp_path / "wordnet.xml.gz"
    with gzip.open(path, "wb") as stream:
        stream.write(xml.encode("utf-8"))

    rows = list(read_open_english_wordnet(path))
    bright_rows = [row for row in rows if row["definition"] == "Giving out much light."]

    assert len(bright_rows) == 2
    by_word = {row["word"]: row for row in bright_rows}
    assert set(by_word) == {"bright", "brilliant"}
    assert by_word["bright"]["example"] == "A bright morning."
    assert by_word["bright"]["synonyms"] == ["brilliant"]
    assert by_word["bright"]["antonyms"] == ["dim"]
    assert by_word["brilliant"]["synonyms"] == ["bright"]


def test_wordnet_rejects_unusable_xml(tmp_path):
    path = tmp_path / "empty.xml.gz"
    with gzip.open(path, "wb") as stream:
        stream.write(b"<LexicalResource/>")

    import pytest

    with pytest.raises(ValueError, match="no usable Synset/LexicalEntry"):
        list(read_open_english_wordnet(path))
