# Deep generation-quality diagnostics

Read-only comparison of the original context-256 and repaired context-256 checkpoints on the same repaired train and validation splits.

Reports:
- Teacher-forced EOS probability, EOS target rank, and top-1 accuracy.
- Token-weighted next-token loss at every position in the 256-token context.
- Loss grouped by first, second, and third-or-later document windows.
- Loss grouped by document token length.
- Corpus token-length distribution, ending punctuation categories, and length-stratified human-review examples.

The script mirrors CausalLMDataset's EOS append, shifted labels, and ignored padding targets. It does not access test data, train, write checkpoints, or mutate datasets.

```bash
python scripts/deep_generation_diagnostics.py \
  --config configs/tinystories-t4-context256-repaired.yaml \
  --checkpoint original=checkpoints/tinystories_t4_context256/latest.pt \
  --checkpoint repaired=checkpoints/tinystories_t4_context256_repaired/latest.pt \
  --output reports/generation-quality-investigation/deep-diagnostics.json \
  --device cuda --batch-size 4
```

Punctuation is a surface heuristic. Teacher-forced EOS prediction alone cannot explain free-running generation.
