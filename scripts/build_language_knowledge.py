#!/usr/bin/env python3
"""Build a separate, provenance-preserving English lexical corpus."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable

NONKID_URL = "https://nonkid.com/data/nonkid-simple-definitions-5000.csv"
KAIKKI_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl"
WORDNET_URL = "https://en-word.net/static/english-wordnet-{version_slug}.xml.gz"
USER_AGENT = "Cogitron-LanguageKnowledge/1.0"
NONKID_ATTRIBUTION = "Data: Nonkid (https://nonkid.com), CC BY 4.0"
WIKTIONARY_ATTRIBUTION = (
    "Wiktionary contributors via Kaikki.org; CC BY-SA 4.0 and GFDL where applicable"
)
WORDNET_ATTRIBUTION = (
    "Open English WordNet, https://github.com/globalwordnet/english-wordnet, CC BY 4.0"
)


def fetch(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reuse completed downloads so reruns do not fetch the 870 MB Kaikki dump again.
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        with destination.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    return destination


def clean(value: Any) -> str:
    if isinstance(value, list):
        value = " ".join(str(item) for item in value)
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def make_record(
    word: Any,
    part_of_speech: Any,
    definition: Any,
    example: Any,
    source: str,
    license_id: str,
    attribution: str,
    source_url: str,
) -> dict[str, Any] | None:
    word = clean(word)
    definition = clean(definition)
    if not word or not definition or len(word) > 100 or len(definition) > 2000:
        return None
    record = {
        "word": word,
        "part_of_speech": clean(part_of_speech).lower(),
        "definition": definition,
        "example": clean(example),
        "synonyms": [],
        "antonyms": [],
        "related_words": [],
        "source": source,
        "source_url": source_url,
        "license": license_id,
        "attribution": attribution,
    }
    key = "|".join(
        (word.casefold(), record["part_of_speech"], definition.casefold(), source)
    )
    record["id"] = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    return record


def read_nonkid(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"word", "short_definition"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected Nonkid CSV columns: {reader.fieldnames}")
        for row in reader:
            record = make_record(
                row.get("word"),
                row.get("parts_of_speech"),
                row.get("short_definition"),
                row.get("example"),
                "nonkid",
                "CC-BY-4.0",
                NONKID_ATTRIBUTION,
                row.get("url") or "https://nonkid.com/open-data",
            )
            if record:
                record["difficulty"] = "common"
                record["rank"] = (
                    int(row["rank"]) if str(row.get("rank", "")).isdigit() else None
                )
                record["main_meaning"] = clean(row.get("main_meaning"))
                yield record


def read_kaikki(path: Path, limit: int | None = None) -> Iterable[dict[str, Any]]:
    emitted = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("lang_code") != "en" or not item.get("word"):
                continue
            for sense in item.get("senses") or []:
                glosses = sense.get("glosses") or (
                    [sense.get("gloss")] if sense.get("gloss") else []
                )
                definition = clean(glosses[:2])
                if not definition:
                    continue
                examples = sense.get("examples") or []
                first_example = examples[0] if examples else {}
                example = clean(
                    first_example.get("text", "")
                    if isinstance(first_example, dict)
                    else first_example
                )
                record = make_record(
                    item["word"],
                    item.get("pos"),
                    definition,
                    example,
                    "wiktionary_kaikki",
                    "CC-BY-SA-4.0; GFDL may also apply",
                    WIKTIONARY_ATTRIBUTION,
                    "https://kaikki.org/dictionary/English/",
                )
                if not record:
                    continue
                record["tags"] = clean(sense.get("tags", []))
                record["synonyms"] = sorted(
                    {
                        clean(relation.get("word"))
                        for relation in sense.get("synonyms", [])
                        if isinstance(relation, dict) and relation.get("word")
                    }
                )
                yield record
                emitted += 1
                if limit is not None and emitted >= limit:
                    return


def _local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def read_open_english_wordnet(path: Path) -> Iterable[dict[str, Any]]:
    """Parse Global WordNet LMF XML (the official OEWN distribution format)."""
    with gzip.open(path, "rb") as stream:
        root = ET.parse(stream).getroot()

    synsets: dict[str, dict[str, Any]] = {}
    lexical_entries: list[tuple[str, str, str]] = []
    for element in root.iter():
        tag = _local_name(element)
        if tag == "Synset":
            synset_id = element.attrib.get("id")
            if not synset_id:
                continue
            definition = ""
            examples = []
            relations = []
            for child in element:
                child_tag = _local_name(child)
                if child_tag == "Definition":
                    definition = clean(" ".join(child.itertext()))
                elif child_tag == "Example":
                    examples.append(clean(" ".join(child.itertext())))
                elif child_tag == "SynsetRelation":
                    relations.append(
                        (child.attrib.get("relType", ""), child.attrib.get("target", ""))
                    )
            synsets[synset_id] = {
                "pos": element.attrib.get("partOfSpeech", ""),
                "definition": definition,
                "examples": examples,
                "relations": relations,
                "lemmas": [],
            }
        elif tag == "LexicalEntry":
            lemma = ""
            pos = ""
            sense_ids = []
            for child in element.iter():
                child_tag = _local_name(child)
                if child_tag == "Lemma":
                    lemma = child.attrib.get("writtenForm", "")
                    pos = child.attrib.get("partOfSpeech", "")
                elif child_tag == "Sense" and child.attrib.get("synset"):
                    sense_ids.append(child.attrib["synset"])
            for sense_id in sense_ids:
                lexical_entries.append((lemma, pos, sense_id))

    for lemma, _pos, synset_id in lexical_entries:
        if synset_id in synsets and lemma:
            synsets[synset_id]["lemmas"].append(lemma)

    for _lemma, _pos, synset_id in lexical_entries:
        data = synsets.get(synset_id)
        if not data or not data["definition"]:
            continue
        synonyms = sorted(set(data["lemmas"]))
        antonyms = []
        for relation, target in data["relations"]:
            if relation == "antonym" and target in synsets:
                antonyms.extend(synsets[target]["lemmas"])
        for lemma in synonyms:
            record = make_record(
                lemma,
                data["pos"],
                data["definition"],
                data["examples"][0] if data["examples"] else "",
                "open_english_wordnet",
                "CC-BY-4.0",
                WORDNET_ATTRIBUTION,
                "https://en-word.net/downloads",
            )
            if record:
                record["synonyms"] = [word for word in synonyms if word != lemma]
                record["antonyms"] = sorted(set(antonyms))
                yield record


def datamuse_rows(words: list[str]) -> Iterable[dict[str, Any]]:
    for word in words:
        url = (
            "https://api.datamuse.com/words?rel_syn="
            + urllib.parse.quote(word)
            + "&max=20"
        )
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                results = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            continue
        terms = sorted(
            {clean(item.get("word")) for item in results if item.get("word")}
        )
        if terms:
            yield {
                "word": word,
                "relation": "synonym",
                "related_words": terms,
                "source": "datamuse_api",
                "source_url": "https://datamuse.com/api/",
                "license": "underlying-source-terms-not-uniformly-identifiable",
                "training_eligible": False,
            }
        time.sleep(0.12)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/language_knowledge"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/source_cache/language_knowledge"),
    )
    parser.add_argument(
        "--include-kaikki",
        action="store_true",
        help="Download and process the large English Wiktionary-derived JSONL.",
    )
    parser.add_argument(
        "--kaikki-limit",
        type=int,
        default=None,
        help="Optional cap on emitted senses for a bounded test run.",
    )
    parser.add_argument(
        "--include-wordnet",
        action="store_true",
        help="Download and parse Open English WordNet 2025+ (about 10 MB compressed).",
    )
    parser.add_argument("--wordnet-version", default="2025+")
    parser.add_argument(
        "--thesaurus",
        action="store_true",
        help="Fetch Datamuse relations; output is explicitly not training eligible.",
    )
    parser.add_argument("--thesaurus-limit", type=int, default=500)
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    nonkid_path = fetch(
        NONKID_URL, args.cache_dir / "nonkid-simple-definitions-5000.csv"
    )
    common = list(read_nonkid(nonkid_path))
    counts = {
        "nonkid": write_jsonl(
            args.output / "nonkid_cc_by_4.0.jsonl", common
        )
    }

    if args.include_kaikki:
        kaikki_path = fetch(KAIKKI_URL, args.cache_dir / "kaikki-english.jsonl")
        counts["wiktionary_kaikki"] = write_jsonl(
            args.output / "wiktionary_cc_by_sa_4.0.jsonl",
            read_kaikki(kaikki_path, args.kaikki_limit),
        )

    if args.include_wordnet:
        if not re.fullmatch(r"\d{4}\+?", args.wordnet_version):
            parser.error("WordNet version must look like 2025 or 2025+.")
        # The official 2025+ filename uses "-plus", not a literal plus sign.
        version_slug = args.wordnet_version.replace("+", "-plus")
        url = WORDNET_URL.format(version_slug=version_slug)
        wordnet_path = fetch(
            url,
            args.cache_dir / f"english-wordnet-{args.wordnet_version}.xml.gz",
        )
        counts["open_english_wordnet"] = write_jsonl(
            args.output / "open_english_wordnet_cc_by_4.0.jsonl",
            read_open_english_wordnet(wordnet_path),
        )

    if args.thesaurus:
        words = [
            record["word"]
            for record in common[: max(0, args.thesaurus_limit)]
        ]
        counts["datamuse_relations"] = write_jsonl(
            args.output / "thesaurus_relations_non_training.jsonl",
            datamuse_rows(words),
        )

    manifest = {
        "schema_version": 1,
        "purpose": "separate lexical research corpus; never auto-merge into TinyStories",
        "source_counts": counts,
        "sources": [
            {
                "name": "Nonkid Open Data",
                "url": "https://nonkid.com/open-data",
                "license": "CC-BY-4.0",
                "attribution": NONKID_ATTRIBUTION,
                "included": True,
            },
            {
                "name": "Wiktionary via Kaikki.org",
                "url": "https://kaikki.org/dictionary/English/",
                "license": "CC-BY-SA-4.0; GFDL may also apply",
                "attribution": WIKTIONARY_ATTRIBUTION,
                "included": args.include_kaikki,
                "separate_shard": True,
            },
            {
                "name": "Open English WordNet",
                "url": "https://en-word.net/downloads",
                "license": "CC-BY-4.0",
                "attribution": WORDNET_ATTRIBUTION,
                "version": args.wordnet_version,
                "included": args.include_wordnet,
            },
            {
                "name": "Datamuse",
                "url": "https://datamuse.com/api/",
                "license": "underlying-source-terms-not-uniformly-identifiable",
                "included": args.thesaurus,
                "training_eligible": False,
            },
        ],
        "warnings": [
            "Review share-alike obligations before combining or redistributing Wiktionary-derived content.",
            "Datamuse output is isolated and not training eligible because source licences may vary.",
            "Structural validation does not prove dictionary definitions are accurate; human review is required.",
            "No TinyStories data, processed datasets, configs, or checkpoints are modified.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "data_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "output": str(args.output),
                "counts": counts,
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
