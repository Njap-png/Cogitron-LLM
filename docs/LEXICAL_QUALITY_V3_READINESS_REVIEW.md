# Cogitron lexical quality-v3: readiness review

## Scope and provenance

This review inspected the published quality-v3 metadata, generation report, audit report, licence register, generator and audit implementation, evaluator implementation, and the complete 50-row synonym/antonym review sample through the connected GitHub and Hugging Face repositories.

The release contains 438,992 examples across 152,459 lemmas: 396,103 train, 21,252 validation, and 21,637 test. Task counts are 217,608 definitions, 66,583 usage examples, 147,027 synonym examples, and 7,774 antonym examples. The recorded sources are Nonkid and Open English WordNet, both declared CC BY 4.0. Kaikki/Wiktionary and Datamuse are excluded from this training-eligible shard.

The published structural audit reports unique IDs, no cross-split lemma leakage, no heuristic flags, and no structural errors. This is a structural/provenance result, not a semantic-quality certificate.

## Semantic screening of the 50 relation examples

This was an AI-assisted screening of the published sample, not an independent human adjudication and not a full-dataset review.

### Clearly plausible examples in the inspected sample

Examples include:
- `range finder` → `rangefinder` (spelling variant)
- `heart murmur` → `cardiac murmur`
- `trash collection` → `garbage collection`, `trash pickup`
- `passive voice` → `active voice`
- `postdate` → `predate`
- `dejected` → `elated`
- `winter solstice` → `summer solstice`
- `wax` (increase in phase) → `wane`

### Needs sense-level adjudication or filtering

- `Mae West` → `West`: abbreviated surname is not a safe interchangeable answer for the person.
- `triolein` → `olein`: related chemical term, but not clearly equivalent.
- `black sumac` → `dwarf sumac`, `mountain sumac`, etc.: common-name/taxonomic relations need source-sense verification.
- `barrage` → `battery`: potentially related military sense, not a dependable synonym in isolation.
- `supersonic` → `sonic`, `subsonic`: `subsonic` is a strong antonym; `sonic` is not reliably an antonym.
- `breastless` → `breasted`: morphologically related but not a clean lexical opposite.
- `middle` → `early`, `late`: these are contextual contrasts, not direct antonyms of the stated temporal sense.
- `handless` → `handed`: potentially ambiguous and not a robust opposite without more context.

These are candidate review findings, not automatic row deletions. The release remains immutable; any accepted changes should be generated into a new version with a traceable exclusion/correction ledger.

## Engineering finding

The generator correctly allowlists the two declared CC BY 4.0 sources and carries source attribution, licence, source URL, and sense context into examples. Structured relation arrays preserve term boundaries. The audit explicitly warns that semantic validation remains manual.

The prediction evaluator previously reported structural status as passed even for zero or partial predictions, without a coverage field, and did not reject duplicate IDs in the gold file. A proposed change in this PR adds explicit complete/incomplete evaluation status, prediction coverage, and duplicate/shape validation. It does not invent predictions or claim model quality.

## Readiness decision

- Dataset structure/provenance: **passed according to the published audit**.
- Semantic relation quality: **not cleared**; the sample contains questionable relation targets.
- Definition and usage quality: **not comprehensively reviewed**.
- Lexical model benchmark: **not run**; no model prediction file was supplied or generated.
- Training: **not approved by this review**. Keep Modal/GPU idle. Use Colab CPU only if a later reproducible CPU-side validation step cannot be completed through GitHub/HF tooling.

Before a full training run, perform a larger stratified semantic review (including definitions and usage), resolve questionable relation rows into a new immutable dataset version, and benchmark a candidate model on the held-out test split with complete prediction coverage and per-task metrics.
