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

## CC BY 4.0 lexical examples and evaluation

Run python scripts/generate_lexical_examples.py to create a separate lexical instruction dataset from the Nonkid and Open English WordNet shards only. The generator requires exact CC-BY-4.0 licence labels, an allowlisted source, and the expected source attribution. It deliberately excludes Kaikki/Wiktionary (CC BY-SA/GFDL review pending) and Datamuse (not training eligible). It creates definition, example-usage, synonym and antonym prompt/response records. A deterministic SHA-256 split by case-insensitive lemma keeps every spelling and sense of a word in only one of train, validation or test. Outputs are written to data/lexical_examples_cc_by_4.0/{train,validation,test}.jsonl with a generation report. This does not start training or modify TinyStories, checkpoints, configs or source shards.

To score model outputs, provide JSONL predictions with example_id and prediction fields, one per line, then run python scripts/evaluate_lexical_predictions.py --predictions path/to/predictions.jsonl. The evaluator compares predictions with the held-out test.jsonl, reports normalized exact match and token F1 overall and by task, and counts unanswered items. It rejects duplicate or unknown prediction IDs. It does not load or modify a model. Generate predictions with a chosen checkpoint only after inspecting the dataset; compare against a no-training baseline before any training decision.

Generated examples are CC BY 4.0 source-derived derivatives. Retain attribution and licence metadata in downstream artifacts and releases.

## Generated lexical example quality audit

Run `python scripts/audit_lexical_examples.py` after generating the CC BY 4.0 lexical examples. The audit checks row structure, unique IDs, split labels, lemma isolation, source allowlisting, licence and attribution consistency, and reports distributions by task, source and split. It also computes conservative heuristic review flags for suspicious definitions, usage examples and relation lists. A deterministic stratified sample is written to `reports/language-knowledge/lexical_example_review_sample.jsonl`; every row with one or more heuristic flags is also exported to `reports/language-knowledge/lexical_example_flagged_review.jsonl` for direct manual inspection. The machine-readable report is `reports/language-knowledge/lexical_example_quality_audit.json`. Heuristic flags are not semantic judgements: manually inspect the sample, especially whether synonyms/antonyms fit the intended sense and usage sentences are grammatical and use the word correctly. This audit does not modify generated examples, source shards, TinyStories or checkpoints, and does not start training.


## Lexical example quality improvements

The lexical example generator preserves source usage examples verbatim. It does not require every WordNet example to contain the exact headword or end in sentence punctuation: source examples may be inflected, multiword, or phrase fragments. Each usage record carries `usage_example_kind` (`sentence` or `phrase_or_fragment`) and uses a prompt that accurately describes the source example rather than claiming it is a newly constructed sentence.

The quality audit uses conservative circular-definition checks so ordinary definitions such as "Possess means to have or own something" are not incorrectly flagged merely because the headword appears at the beginning. Relation prompts explicitly include the intended definition/sense. The audit reports usage-example kinds and checks that relation examples retain sense context. Automated flags are not semantic approval; manual review remains required before training.

Regenerate and audit with:

```bash
python scripts/generate_lexical_examples.py
python scripts/audit_lexical_examples.py
```

The audit, stratified review sample, and complete flagged-row export are written to `reports/language-knowledge/lexical_example_quality_audit.json`, `reports/language-knowledge/lexical_example_review_sample.jsonl`, and `reports/language-knowledge/lexical_example_flagged_review.jsonl`. The generation report is written to `data/lexical_examples_cc_by_4.0/generation_report.json`. When publishing to a Hugging Face dataset repository, preserve these paths or document any deliberate relocation. Keep the existing published dataset as an immutable baseline until a regenerated version has passed tests, structural audit, licence checks, and human review.


## Structured lexical relations

Newly generated synonym and antonym examples include a structured `relation_terms` array in addition to the backward-compatible display response. This preserves relation terms containing commas and allows exact, case-insensitive duplicate and target-term checks without incorrectly splitting proper names. Relation terms are deduplicated case-insensitively while preserving one original spelling. Short structured relation answers (including valid abbreviations) are not automatically flagged solely for being short. Older releases without `relation_terms` retain a comma-splitting fallback, which is less reliable for terms containing commas. Regenerate into a new versioned release rather than overwriting a previously published baseline.
