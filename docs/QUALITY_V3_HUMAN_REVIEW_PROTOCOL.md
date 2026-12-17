# Quality-v3 human semantic review protocol

## Purpose and status

This protocol supports human adjudication of the quality-v3 lexical-example sample. The existing automated audit and model-assisted screening are triage only; neither establishes semantic correctness. Do not describe the sample or release as human-approved until qualified reviewers complete and document this protocol.

The review sample is:
`versions/quality-v3/reports/lexical_example_review_sample.jsonl` (720 examples; 40 in each of 18 task/split/source strata). The earlier AI-assisted screen covered 180 examples, with an additional 50 relation examples reviewed for triage. Those screens are not independent human judgments.

## Reviewer procedure

1. Review each example independently before discussing it with another reviewer.
2. Read the target word, prompt, source, task, supplied answer, and source attribution. For definitions and usage, judge the answer in the stated sense and context.
3. For synonyms, decide whether each proposed term is substitutable for the target in the relevant sense and part of speech. Related concepts, broader/narrower terms, spelling variants, and merely associated words are not automatically synonyms.
4. For antonyms, decide whether each term expresses a genuine contrast for the same sense and part of speech. Contextual opposites and morphological lookalikes are not automatically antonyms.
5. Check taxonomy/common-name claims against the cited source sense. If a scientific name and common name are equivalent, record that the relation is taxonomic/name equivalence where relevant.
6. Record offensive, archaic, regional, or register-sensitive language explicitly. Do not silently normalize slurs or hide register information.
7. If evidence is insufficient, choose `uncertain`; do not guess. Record a short rationale and the source evidence needed to resolve it.

## Required annotation fields

Create one annotation row per reviewed example with these fields:

- `example_id`: exact ID from the sample.
- `reviewer_id`: reviewer initials or assigned non-identifying code.
- `decision`: `accept`, `reject`, or `uncertain`.
- `issue_type`: e.g. `wrong_sense`, `not_synonymous`, `not_antonymous`, `taxonomy`, `register`, `grammar`, `low_information`, `source_problem`, or `other`.
- `corrected_answer`: suggested replacement only when evidence supports one; otherwise leave blank.
- `rationale`: concise explanation tied to the target sense.
- `evidence`: source citation, dictionary entry, or other verifiable evidence.
- `confidence`: `high`, `medium`, or `low`.

## Adjudication and release gates

- Have two reviewers independently assess all relation examples in the sample and a representative portion of definition/usage examples.
- Resolve disagreements through a third adjudicator or a documented consensus meeting. Preserve original independent decisions.
- Report agreement separately by task and source; do not collapse `uncertain` into `accept`.
- Summarize accepted, rejected, uncertain, and issue-type counts for each stratum.
- Any dataset correction must be made as a new immutable version with a new audit. Never edit the published quality-v3 prefix in place.
- A sample review is not proof that every row in the 438,992-example release is correct. State the sample size and sampling method in any readiness claim.

## Known candidate issues to explicitly check

The previous model-assisted screen flagged these as candidates for human verification, not established errors:

- `Mae West` / `West`: person-name abbreviation may not be interchangeable.
- `triolein` / `olein`: related terms may not be equivalent.
- `black sumac` and other sumac common names: verify taxonomy and source sense.
- `barrage` / `battery`: related military senses do not guarantee synonymy.
- `supersonic` / `sonic` / `subsonic`: verify direct antonymy.
- `breastless` / `breasted`, `handless` / `handed`: verify whether these are true lexical opposites.
- `middle` / `early` / `late`: contextual contrast may not be direct antonymy.
- `marshal` / `marshall`: check spelling, name, and part-of-speech distinctions.
- Taxonomic labels such as `Carcharodon` / `genus Carcharodon`: check redundancy and educational value.
- Offensive variants around `honky`: verify register and whether the example is appropriate for the intended dataset.
- Common/scientific name pairs such as `Tilia heterophylla` and `Mustela nivalis`: verify exact taxonomic equivalence and label it clearly.

These examples must be checked against their original source records and senses. Do not remove or rewrite records solely because an automated reviewer flagged them.

## Completion report template

Record: sample version and commit; number of reviewers; number of examples independently reviewed; per-task/source decisions; inter-reviewer agreement; adjudicated disagreements; issue categories; corrections proposed; and whether any new dataset version was created. Keep the raw annotation file and adjudication log with the report.
