# Cogitron lexical quality-v3: readiness review

## Scope and provenance

This review inspected the published quality-v3 metadata, generation report, audit report, licence register, generator and audit implementation, evaluator implementation, the complete 50-row synonym/antonym sample, and a 180-row stratified subset of the 720-row general review sample through the connected GitHub and Hugging Face repositories.

The release contains 438,992 examples across 152,459 lemmas: 396,103 train, 21,252 validation, and 21,637 test. Task counts are 217,608 definitions, 66,583 usage examples, 147,027 synonym examples, and 7,774 antonym examples. The recorded sources are Nonkid and Open English WordNet, both declared CC BY 4.0. Kaikki/Wiktionary and Datamuse are excluded from this training-eligible shard.

The published structural audit reports unique IDs, no cross-split lemma leakage, no heuristic flags, and no structural errors. This is a structural/provenance result, not a semantic-quality certificate.

## Semantic screening

This is AI-assisted screening, not independent human adjudication. The full general review sample contains 720 examples: 40 for each of 18 task/split/source strata. The expanded screening below inspected 10 examples from each stratum (180 total), plus all 50 rows in the dedicated relation sample. It is not a full-dataset semantic review.

### Relation examples that appear sound

Examples include:
- `range finder` → `rangefinder` (spelling variant)
- `heart murmur` → `cardiac murmur`
- `trash collection` → `garbage collection`, `trash pickup`
- `passive voice` → `active voice`
- `postdate` → `predate`
- `dejected` → `elated`
- `winter solstice` → `summer solstice`
- `wax` (increase in phase) → `wane`
- `invasive` (medical technique) → `noninvasive`
- `hypotonicity` → `hypertonicity`
- `descending node` → `ascending node`
- `pungent` → `acrid`
- `performing artist` → `performer`
- `paleogeography` → `palaeogeography`

### Relation examples needing adjudication

- `Mae West` → `West`: abbreviated surname is not a safe interchangeable answer for the person.
- `triolein` → `olein`: related chemical term, but not clearly equivalent.
- `black sumac` → `dwarf sumac`, `mountain sumac`, etc.: common-name/taxonomic relations need source-sense verification.
- `barrage` → `battery`: potentially related military sense, not a dependable synonym in isolation.
- `supersonic` → `sonic`, `subsonic`: `subsonic` is a strong antonym; `sonic` is not reliably an antonym.
- `breastless` → `breasted`: morphologically related but not a clean lexical opposite.
- `middle` → `early`, `late`: contextual contrasts, not clear direct antonyms for the supplied temporal sense.
- `handless` → `handed`: potentially ambiguous and not a robust opposite without more context.
- `marshal` → `marshall`: likely spelling/name confusion rather than a dependable synonym in the supplied sense.
- `Carcharodon` → `genus Carcharodon` and `genus Scirpus` → `Scirpus`: taxonomic label expansion/repetition; low-value targets that should be reviewed.
- `honky` → `honkey`, `honkie`, `whitey`: offensive/slur-related terms; the dataset needs register and offensiveness handling so a model does not present these as neutral synonyms.
- `Tilia heterophylla` → `cottonwood`, `white basswood`: common-name/taxonomic equivalence needs source-sense verification.
- `Old World least weasel` → `Mustela nivalis`: scientific-name equivalence appears plausible, but taxonomic names should be explicitly identified as such.

These are candidate review findings, not automatic row deletions. The release remains immutable; any accepted changes should be generated into a new version with a traceable exclusion/correction ledger.

### Definitions and usage

The 60 sampled definition rows (30 Nonkid and 30 Open English WordNet across splits) were generally coherent and sense-specific at a surface level. Nonkid responses are full learner-friendly explanations; WordNet responses are compact glosses. This does not establish full coverage, completeness, age suitability, or absence of subtle sense errors.

The 60 sampled Nonkid usage rows were grammatical and generally used the target lemma naturally. The 60 sampled WordNet usage rows preserve source examples as intended, including phrases and fragments. Some are not literal occurrences of the headword because WordNet uses paraphrases or related expressions (for example, `assort` illustrated by a sentence using `classify`, and `give the axe` illustrated by `fired`). The policy is to preserve source examples, not falsely claim exact surface-form occurrence. These cases should be treated as sense/illustration quality review, not automatic format errors.

Potential issues in the sample:
- Some WordNet examples are only indirectly illustrative and need sense-fit review.
- Register-sensitive or offensive lexical relations lack an explicit register field.
- Taxonomic common-name/scientific-name equivalence is not consistently made explicit in prompts.
- The current heuristic audit cannot assess synonym/antonym correctness, definition informativeness, grammaticality, or harmful register context.

## Engineering finding

The generator allowlists the two declared CC BY 4.0 sources and carries source attribution, licence, source URL, and sense context into examples. Structured relation arrays preserve term boundaries. The audit explicitly warns that semantic validation remains manual.

PR #59 is merged. The prediction evaluator now reports explicit complete/incomplete evaluation status and prediction coverage, rejects duplicate gold and prediction IDs, and validates row shapes. Its metrics still score only supplied predictions; unanswered items are excluded from exact-match and token-F1 denominators, so coverage must always be reported alongside scores.

## Readiness decision

- Dataset structure/provenance: **passed according to the published audit**.
- Semantic relation quality: **not cleared**; the stratified sample contains questionable, low-value, and register-sensitive targets.
- Definition and usage quality: **promising in the inspected sample, not comprehensively reviewed**.
- Lexical model benchmark: **not run**; no model prediction file was supplied or generated.
- Training: **not approved by this review**. Keep Modal/GPU idle. Use Colab CPU only if a reproducible CPU-side validation step cannot be completed through GitHub/HF tooling.

Before full training, expand the review of relation targets and register-sensitive vocabulary, adjudicate the flagged candidate cases, decide how taxonomic aliases and offensive register are represented, and publish accepted corrections as a new immutable dataset version. Then benchmark a candidate lexical model on the held-out test split with complete prediction coverage and per-task metrics.


## CPU baseline benchmark procedure

A deterministic CPU-only prediction runner is available at `scripts/run_lexical_benchmark.py`. It reads only rows labeled `test`, preserves example IDs, writes one prediction per row, uses greedy decoding, and pins the default TinyStories checkpoint to Hub revision `6d634da39261746426d1940a771084fb7c524082`. The runner does not train, alter model weights, or use GPU/Modal compute.

The current `Cogitron-TinyStories-1550` checkpoint was trained on TinyStories, not on the lexical task. Its output is therefore a **diagnostic baseline only**, not evidence of lexical-task readiness or a fair comparison against a model trained for lexical instruction following. The benchmark should be run on Colab CPU only after fetching the quality-v3 test split at immutable dataset commit `55b9f8e2cc4668cdc0459c06a1fed766276cf034`.

Example smoke run (first 100 test rows):

```bash
python scripts/run_lexical_benchmark.py \
  --gold data/lexical_examples_cc_by_4.0/test.jsonl \
  --predictions reports/language-knowledge/tinystories_baseline_100.jsonl \
  --limit 100
python scripts/evaluate_lexical_predictions.py \
  --gold data/lexical_examples_cc_by_4.0/test.jsonl \
  --predictions reports/language-knowledge/tinystories_baseline_100.jsonl \
  --output reports/language-knowledge/tinystories_baseline_100_metrics.json
```

Remove `--limit 100` for the full held-out test split. A limited run is explicitly partial and must not be presented as full-split evaluation. Always retain coverage and per-task metrics. Do not use the test results to tune prompts or training settings; use validation data for iteration and reserve test results for final reporting.
