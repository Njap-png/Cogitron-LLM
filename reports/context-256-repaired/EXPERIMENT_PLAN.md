# Repaired-corpus context-256 continuation

## Purpose
Measure whether targeted, verified text repair improves the existing context-256
research checkpoint without changing architecture, tokenizer, objective, or data
split membership.

## Data provenance
- Source: the existing TinyStories train/validation/test datasets.
- Transformation: the exact allowlisted replacements in
  `scripts/validate_and_build_repaired_dataset.py`.
- Exhaustive scan: all 9,500 train, 250 validation, and 250 test rows.
- Repaired rows: 694 train, 19 validation, 19 test.
- Remaining allowlisted markers: zero in all splits.
- Separate output datasets were saved and reloaded successfully.
- Original source datasets were not modified.
- Full validation report: `reports/story-corpus-quality/full-repair-validation.json`.

## Training design
- Initialize from `checkpoints/tinystories_t4_context256/latest.pt` (step 9000).
- Context length 256; model dimensions and tokenizer unchanged.
- 2,500 additional steps, batch size 4, one accumulation step: 2.56M token positions.
- Learning rate 1.5e-5 with cosine minimum ratio 1.0, giving a constant low-rate continuation.
- Output goes to a new checkpoint directory; original checkpoint remains intact.
- RSI and synthetic-data evolution remain disabled.

## Evaluation requirements
Evaluate the repaired continuation and the unmodified context-256 checkpoint on
identical repaired validation and test splits. Report loss, perplexity, accuracy,
top-5 accuracy, and generated samples from the same fixed prompts and decoding
settings. Keep the original context-256 metrics as historical reference, but note
that its evaluation used the uncorrected text in the held-out splits.

## Decision gate
Do not promote this checkpoint based only on lower loss. Review held-out metrics,
fixed-prompt generations, and a blind side-by-side sample review. Keep both
checkpoints and both dataset versions regardless of outcome.
