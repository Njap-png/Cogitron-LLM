#!/usr/bin/env python3
"""Build a separate, provenance-preserving English lexical corpus."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, urllib.error, urllib.parse, urllib.request, time
from pathlib import Path
from typing import Any, Iterable

NONKID_URL = "https://nonkid.com/data/nonkid-simple-definitions-5000.csv"
KAIKKI_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl"
UA = "Cogitron-LanguageKnowledge/1.0"
NONKID_ATTR = "Data: Nonkid (https://nonkid.com), CC BY 4.0"
WIKT_ATTR = "Wiktionary contributors via Kaikki.org; CC BY-SA 4.0 and GFDL where applicable"
WN_ATTR = "Open English WordNet, https://github.com/globalwordnet/english-wordnet, CC BY 4.0"

def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as response, dest.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    return dest

def clean(value: Any) -> str:
    if isinstance(value, list): value = " ".join(map(str, value))
    if not isinstance(value, str): return ""
    return re.sub(r"\\s+", " ", value).strip()

def make_record(word, pos, definition, example, source, license_id, attribution, url):
    word, definition = clean(word), clean(definition)
    if not word or not definition or len(word) > 100 or len(definition) > 2000: return None
    row = {"word": word, "part_of_speech": clean(pos).lower(), "definition": definition,
           "example": clean(example), "synonyms": [], "antonyms": [], "related_words": [],
           "source": source, "source_url": url, "license": license_id, "attribution": attribution}
    key = "|".join((word.casefold(), row["part_of_speech"], definition.casefold(), source))
    row["id"] = hashlib.sha256(key.encode()).hexdigest()[:20]
    return row

def read_nonkid(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"word", "short_definition"}.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected Nonkid CSV columns: {reader.fieldnames}")
        for r in reader:
            row = make_record(r.get("word"), r.get("parts_of_speech"), r.get("short_definition"),
                              r.get("example"), "nonkid", "CC-BY-4.0", NONKID_ATTR,
                              r.get("url") or "https://nonkid.com/open-data")
            if row:
                row["difficulty"] = "common"
                row["rank"] = int(r["rank"]) if str(r.get("rank", "")).isdigit() else None
                row["main_meaning"] = clean(r.get("main_meaning"))
                yield row

def read_kaikki(path: Path, limit=None):
    emitted = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            try: item = json.loads(line)
            except json.JSONDecodeError: continue
            if item.get("lang_code") != "en" or not item.get("word"): continue
            for sense in item.get("senses") or []:
                glosses = sense.get("glosses") or ([sense.get("gloss")] if sense.get("gloss") else [])
                definition = clean(glosses[:2])
                if not definition: continue
                examples = sense.get("examples") or []
                ex = examples[0] if examples else {}
                example = clean(ex.get("text", "") if isinstance(ex, dict) else ex)
                row = make_record(item["word"], item.get("pos"), definition, example,
                                  "wiktionary_kaikki", "CC-BY-SA-4.0; GFDL may also apply",
                                  WIKT_ATTR, "https://kaikki.org/dictionary/English/")
                if not row: continue
                row["tags"] = clean(sense.get("tags", []))
                row["synonyms"] = sorted({clean(x.get("word")) for x in sense.get("synonyms", [])
                                          if isinstance(x, dict) and x.get("word")})
                yield row
                emitted += 1
                if limit is not None and emitted >= limit: return

def read_wordnet_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            try: item = json.loads(line)
            except json.JSONDecodeError: continue
            for word in item.get("words") or [item.get("word", "")]:
                row = make_record(word, item.get("pos"), item.get("definition"), item.get("example"),
                                  "open_english_wordnet", "CC-BY-4.0", WN_ATTR,
                                  item.get("source_url") or "https://github.com/globalwordnet/english-wordnet")
                if row:
                    for field in ("synonyms", "antonyms", "related_words"):
                        row[field] = sorted(set(item.get(field, [])))
                    yield row

def datamuse_rows(words):
    for word in words:
        url = "https://api.datamuse.com/words?rel_syn=" + urllib.parse.quote(word) + "&max=20"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=20) as response: data = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError): continue
        terms = sorted({clean(x.get("word")) for x in data if x.get("word")})
        if terms:
            yield {"word": word, "relation": "synonym", "related_words": terms,
                   "source": "datamuse_api", "source_url": "https://datamuse.com/api/",
                   "license": "underlying-source-terms-not-uniformly-identifiable",
                   "training_eligible": False}
        time.sleep(0.12)

def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\\n")
            count += 1
    return count

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/language_knowledge"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/source_cache/language_knowledge"))
    p.add_argument("--include-kaikki", action="store_true", help="Download the large English Wiktionary-derived JSONL.")
    p.add_argument("--kaikki-limit", type=int, default=None, help="Optional cap on emitted senses for a test run.")
    p.add_argument("--wordnet-jsonl", type=Path, help="Open English WordNet JSONL export; see project docs for schema.")
    p.add_argument("--thesaurus", action="store_true", help="Fetch Datamuse relations; output is NOT training eligible.")
    p.add_argument("--thesaurus-limit", type=int, default=500)
    a = p.parse_args()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    nk = fetch(NONKID_URL, a.cache_dir / "nonkid-simple-definitions-5000.csv")
    common = list(read_nonkid(nk))
    counts = {"nonkid": write_jsonl(a.output / "nonkid_cc_by_4.0.jsonl", common)}
    if a.include_kaikki:
        k = fetch(KAIKKI_URL, a.cache_dir / "kaikki-english.jsonl")
        counts["wiktionary_kaikki"] = write_jsonl(a.output / "wiktionary_cc_by_sa_4.0.jsonl",
                                                   read_kaikki(k, a.kaikki_limit))
    if a.wordnet_jsonl:
        if not a.wordnet_jsonl.is_file(): p.error(f"File not found: {a.wordnet_jsonl}")
        counts["open_english_wordnet"] = write_jsonl(
            a.output / "open_english_wordnet_cc_by_4.0.jsonl", read_wordnet_jsonl(a.wordnet_jsonl))
    if a.thesaurus:
        counts["datamuse_relations"] = write_jsonl(
            a.output / "thesaurus_relations_non_training.jsonl",
            datamuse_rows([r["word"] for r in common[:max(0, a.thesaurus_limit)]]))
    manifest = {
        "schema_version": 1,
        "purpose": "separate lexical research corpus; never auto-merge into TinyStories",
        "source_counts": counts,
        "sources": [
            {"name": "Nonkid Open Data", "url": "https://nonkid.com/open-data",
             "license": "CC-BY-4.0", "attribution": NONKID_ATTR, "included": True},
            {"name": "Wiktionary via Kaikki.org", "url": "https://kaikki.org/dictionary/English/",
             "license": "CC-BY-SA-4.0; GFDL may also apply", "attribution": WIKT_ATTR,
             "included": a.include_kaikki, "separate_shard": True},
            {"name": "Open English WordNet", "url": "https://github.com/globalwordnet/english-wordnet",
             "license": "CC-BY-4.0", "attribution": WN_ATTR, "included": bool(a.wordnet_jsonl)},
            {"name": "Datamuse", "url": "https://datamuse.com/api/",
             "license": "underlying-source-terms-not-uniformly-identifiable",
             "included": a.thesaurus, "training_eligible": False}],
        "warnings": [
            "Review share-alike obligations before combining or redistributing Wiktionary-derived content.",
            "Datamuse output is isolated and not training eligible because source licences may vary.",
            "Structural validation does not prove dictionary definitions are accurate; human review is required.",
            "No TinyStories data, processed datasets, configs, or checkpoints are modified."]}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "output": str(a.output), "counts": counts}, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
