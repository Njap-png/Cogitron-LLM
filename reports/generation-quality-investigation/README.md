# Generation-quality investigation

This is a read-only diagnostic run. It does not train, modify source datasets, alter checkpoints, or publish model artifacts.

The script compares named checkpoints across eight fixed story prompts and three transparent decoding settings (conservative sampling, balanced sampling, and greedy decoding). It records:

- prompt token counts, context truncation, and the exact retained prompt;
- EOS emission and whether generation ended at EOS or the token limit;
- generated continuations and simple repetition/length/punctuation statistics;
- length-stratified raw examples from train and validation splits.

The report deliberately excludes the test split from corpus sampling. Heuristic statistics are triage signals only; human review remains necessary for narrative coherence.

## Colab usage

After pulling the latest main branch and installing the package in editable mode:

```bash
python scripts/investigate_generation_quality.py \
  --config configs/tinystories-t4-context256-repaired.yaml \
  --checkpoint original=checkpoints/tinystories_t4_context256/latest.pt \
  --checkpoint repaired=checkpoints/tinystories_t4_context256_repaired/latest.pt \
  --device cuda \
  --output reports/generation-quality-investigation/investigation.json
```

The output is local JSON under reports/; it is not uploaded or used to promote a checkpoint.
