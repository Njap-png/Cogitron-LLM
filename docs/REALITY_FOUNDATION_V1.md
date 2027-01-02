# Cogitron Reality Foundation v1

## Goal

Add an evidence-aware grounding layer to Cogitron so generated claims can be
checked against sourced knowledge and scientific/mathematical constraints.
This does not imply that a text model directly perceives reality. The
foundation represents what is known, how it is known, when it applies, and
where evidence conflicts.

## Components

1. **Grounded data** — each fact carries a domain, source, confidence, relation
   type, optional validity dates, and an evidence note. No unsupported fact is
   silently promoted to ground truth.
2. **Mathematical and physical consistency** — benchmark tasks cover units,
   dimensions, arithmetic, proportionality, conservation, kinematics, and
   explicitly stated assumptions. Validators distinguish exact laws from
   approximations and domain-dependent rules.
3. **Causal reasoning** — retain the existing prompt/response causal dataset
   objective, but label causal claims separately from correlations and require
   intervention/counterfactual evidence where appropriate. A causal label in
   text alone is not proof of causality.
4. **Contradiction detection** — compare claims sharing a subject and predicate
   over overlapping validity periods. Surface conflicts with provenance; do
   not auto-select the highest-confidence claim.
5. **Structured reality memory** — JSONL claim store with query and round-trip
   persistence. A future retrieval adapter can supply relevant claims to the
   model and attach citations to answers.
6. **Scientific breadth** — use domain tags for mathematics, physics, biology,
   chemistry, statistics, control theory, and computer science. Each domain
   needs curated, licensed sources and domain-expert review.

## Claim schema

Each JSONL row is a RealityClaim:

- subject, predicate, object: normalized proposition components
- domain: controlled broad domain label
- source: stable source name or URI (required)
- confidence: source/curation confidence in [0, 1], not model certainty
- relation_type: typed relation such as causes, correlates_with, conserves,
  greater_than, or has_property
- valid_from, valid_to: optional ISO dates
- evidence_note: assumptions, conditions, or citation detail

The v1 Python store validates records, queries by subject/predicate/domain,
persists JSONL, and reports possible overlapping contradictions.

## Training and evaluation plan

Do not add a nonzero reality loss until there is a curated dataset and a
validated mapping from each training example to a computable target. The
first experiment should be retrieval/verification, not an architecture change.

Build train/validation splits by source and topic to reduce leakage. Keep the
existing held-out test split sealed. Include:
- fact retrieval with source attribution;
- unit and dimensional consistency;
- arithmetic and conservation checks;
- causal-vs-correlational classification;
- counterfactual and intervention reasoning;
- time-sensitive facts with validity windows;
- contradiction detection and abstention when evidence is insufficient;
- calibration (Brier score, ECE) and citation correctness.

Report accuracy, coverage, calibration, source attribution precision, conflict
recall, latency, and per-domain results. A correct answer without valid
evidence must not receive full grounding credit.

## Loss design (later, only after data validation)

A future objective may be:

    L = L_language + lambda_fact L_fact + lambda_consistency L_consistency

L_fact must be computed only where structured evidence provides an
unambiguous target. L_consistency should operate on verified symbolic
constraints or carefully labeled pairs, not vague notions of realism.
Start with coefficients 0.01 and 0.02 in isolated ablations, and retain the
zero-coefficient baseline. Never combine all auxiliary objectives in the first
experiment.

## Safety and epistemic rules

- Preserve source, date, units, assumptions, and uncertainty.
- Distinguish observation, inference, hypothesis, consensus, and law.
- Distinguish causal relationships from correlation.
- Do not force agreement when reputable sources conflict.
- Allow abstention and say what evidence is missing.
- Do not treat a high confidence score as proof.
- Avoid training on test data or using test metrics to tune the system.
- Track licenses and attribution for all imported datasets and references.

## Implementation status

- v1 claim schema, validation, JSONL persistence, query, and conservative
  conflict detection are implemented in cogitron.reality.
- Existing causal objective remains available; this foundation does not
  change its coefficient or default training behavior.
- Model-side retrieval, domain-specific validators, curated corpus, and
  learned consistency losses remain gated on data and evaluation evidence.
