# Generation quality diagnostics

This diagnostic is deliberately separate from training. It reads the existing local
checkpoint, tokenizer and already-ingested train/validation/test datasets. It does
not download data, alter weights, publish a new checkpoint, or start training.

## Run on the Colab T4 runtime

Clone the latest repository main branch before running:

```bash
git clone https://github.com/Njap-png/Cogitron-LLM.git
cd Cogitron-LLM
git checkout main
git pull --ff-only
pip install -e .
```

If the long-run checkpoint and data are already present in the Colab runtime:

```bash
python scripts/diagnose_generation.py \
  --config configs/tinystories-t4-longrun.yaml \
  --checkpoint checkpoints/tinystories_t4_longrun/best.pt \
  --output reports/generation-quality-diagnostics \
  --device cuda
```

The script writes a JSON report containing:
- Exact duplicate, short-document, text-corruption and split-overlap checks.
- Tokenizer vocabulary/EOS metadata and encode/decode round-trip checks.
- Causal next-token window alignment and masked-padding checks.
- Six controlled temperature/top-k/top-p/repetition-penalty combinations over five fixed prompts.
- Saved continuations and a lightweight repetition/empty-output audit.

The heuristic audit is only a regression signal. Human review of the saved samples
is required before choosing a sampling configuration.

## Findings already established from the current config and code

- The long-run model uses a 128-token context window. This is short for multi-sentence
  story continuation and is a plausible architectural bottleneck.
- The tokenizer is GPT-2 byte-level BPE with vocabulary size 50,257; EOS is appended
  to each document in the causal dataset.
- The training objective is standard causal next-token cross entropy. Input/target
  pairs are shifted by one token; padded target positions are ignored with -100.
- The current training run disabled RSI. No synthetic self-generated text was mixed
  into this checkpoint.
- Sampling settings must be compared on the same fixed prompts; do not infer a best
  temperature from one generation.

## Next controlled training experiment

Do not overwrite the published step-6500 checkpoint. First inspect diagnostics.
If tokenizer round-trip, corpus quality and split checks pass, run a separate
experiment with a longer context (start with 256 tokens) and otherwise preserve
the tokenizer, data split, model width/depth, and optimizer settings as closely
as possible. Since sequence length changes training compute and token exposure,
compare checkpoints at matched token budgets, not merely matched step counts.
Keep the original test split untouched until final evaluation. Only publish a new
Hugging Face checkpoint if validation improves and held-out test evaluation confirms
the improvement.

Do not change the language-model objective or add synthetic/self-generated data in
the same experiment as the context-length change. That would confound the result.
