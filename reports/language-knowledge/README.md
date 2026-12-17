# Cogitron Language Knowledge

A separate lexical corpus builder. It does not modify TinyStories, existing processed datasets, configs or checkpoints.

## Sources and licences

- Nonkid Open Data: 5,000 common words, plain definitions, parts of speech and examples. CC BY 4.0; retain the attribution: Data: Nonkid (https://nonkid.com), CC BY 4.0.
- Kaikki English Wiktionary: large Wiktionary-derived JSONL with senses, glosses, examples and relations. Wiktionary content is CC BY-SA 4.0 and GFDL where applicable. It is kept in a separate shard; review share-alike obligations before combining or distributing.
- Open English WordNet: semantic definitions, examples and semantic/lexical relations, CC BY 4.0. The builder downloads the official GWA WN-LMF XML and converts it into a separate JSONL shard.
- Datamuse API: thesaurus-style synonym relations. Underlying source licences may vary, so these results are stored separately and marked not training eligible.

## Build source data

Small initial build: `python scripts/build_language_knowledge.py`

Include the large Wiktionary-derived dump: `python scripts/build_language_knowledge.py --include-kaikki`

Bounded test of the large source: `python scripts/build_language_knowledge.py --include-kaikki --kaikki-limit 10000`

Add thesaurus relations: `python scripts/build_language_knowledge.py --thesaurus --thesaurus-limit 500`

Include Open English WordNet: `python scripts/build_language_knowledge.py --include-wordnet --wordnet-version 2025+`

## Loss-minimizing Kaikki deduplication

The source-derived Kaikki shard is preserved exactly as built. To create a separate normalized derivative after building it, run:

```bash
python scripts/deduplicate_kaikki.py
```

The default output is `data/language_knowledge/wiktionary_cc_by_sa_4.0_deduplicated.jsonl`; the original `wiktionary_cc_by_sa_4.0.jsonl` is never modified. A SQLite working database is used so the 1.8-million-record shard can be processed without holding the entire corpus in RAM.

Records are grouped only when normalized word, part of speech, normalized definition and source match. The derivative preserves all distinct original spellings in `word_variants`, definition forms in `definition_variants`, non-empty examples in `examples`, and the union of tags, synonyms, antonyms and related words. It retains `example` as a backward-compatible preferred example, carries forward source URL/licence/attribution, adds `source_record_count`, and creates a deterministic ID. Conflicting source/licence/attribution metadata causes the transformation to stop rather than silently merge incompatible records.

The script writes a machine-readable audit to `reports/language-knowledge/kaikki_deduplication_audit.json`. It skips malformed or structurally incomplete lines and reports them; inspect this count before using the derivative. This output is a research derivative, not automatically approved for model training. Review Wiktionary share-alike obligations before combining or redistributing it.

## Existing outputs

- `data/language_knowledge/nonkid_cc_by_4.0.jsonl`
- `data/language_knowledge/wiktionary_cc_by_sa_4.0.jsonl` (optional source-derived shard)
- `data/language_knowledge/wiktionary_cc_by_sa_4.0_deduplicated.jsonl` (optional derived shard)
- `data/language_knowledge/open_english_wordnet_cc_by_4.0.jsonl` (optional)
- `data/language_knowledge/thesaurus_relations_non_training.jsonl` (optional)
- `data/language_knowledge/data_manifest.json`

Never concatenate dictionary rows into TinyStories. Keep source boundaries, review samples and licence compatibility, and evaluate definition, usage, synonym and held-out vocabulary tasks separately. Preserve all current checkpoints.

## Lexical quality audit and sense organization

Run a review-oriented audit and organize the deduplicated Kaikki derivative by normalized lemma and part of speech:

```bash
python scripts/prepare_kaikki_lexicon.py
```

The default input is the deduplicated Kaikki shard. The output is `wiktionary_organized_senses_research.jsonl`; the report is `reports/language-knowledge/kaikki_lexical_quality_report.json`. This pass keeps different parts of speech, definitions, sources, source URLs, attribution and licences separate. Distinct senses are retained; equivalent case-insensitive definitions are represented together with all source rows and variants. Quality checks flag missing/oversized fields, placeholder or very short definitions, control characters, missing provenance, and malformed optional field types. Flags are review signals only: rows are not silently deleted. The organized output remains `training_eligible: false`; this is a research preparation step, not authorization to train or redistribute share-alike material.
