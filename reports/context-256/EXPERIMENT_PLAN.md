# Context-256 controlled continuation

## Purpose
Test whether doubling the available context improves story continuation while preserving the tokenizer, corpus splits, model width/depth, RoPE, RMSNorm, causal next-token objective, batch size, AdamW family, weight decay and beta settings.

## Starting point and isolation
- Source checkpoint: step 6500, `checkpoints/tinystories_t4_longrun/best.pt`.
- New output: `checkpoints/tinystories_t4_context256/`; do not overwrite the 128-token run.
- Context: 256 (from 128).
- Target: 9000 global steps, i.e. 2500 additional steps.
- Batch size 4, gradient accumulation 1. Nominal token exposure is approximately matched: 2500 × 4 × 256 versus 5000 × 4 × 128. Actual valid target-token counts must be taken from the training logs because final document windows can be shorter.
- The checkpoint transplant expands the model's positional capacity. It intentionally drops AdamW moments on architecture growth. This is a fresh optimizer continuation, not a bitwise resume. The cosine schedule continues on the global step cursor from 6500 to 9000, with no second warmup.

## Colab execution
Clone the latest main branch first, then switch to this experiment branch after its PR is merged. Ensure the original dataset/tokenizer and the step-6500 checkpoint are already present in the Colab workspace. Do not re-ingest or regenerate splits.

```bash
git clone https://github.com/Njap-png/Cogitron-LLM.git
cd Cogitron-LLM
git checkout main
git pull --ff-only
pip install -e .
cogitron train --config configs/tinystories-t4-context256.yaml
```

The explicit resume path in the config prevents accidental auto-resume from a new output directory. Verify the startup log says context 256, 21,125,376 parameters (the +24,576 count is the expanded, unused learned-position table; RoPE remains the active positional method), and checkpoint transplant from 4L/192d to 4L/192d. The optimizer is expected to start fresh. Stop if it says fresh model initialization or cannot load the checkpoint.

## Evaluation and promotion gate
1. Keep the test split untouched during training; use validation every 250 steps.
2. Save best/latest only under the context256 output directory.
3. Evaluate best context256 and the original step-6500 checkpoint on the same validation and test protocol, same tokenizer and deterministic evaluation settings.
4. Compare validation loss, test loss/perplexity, valid target tokens processed, training time, and human-readable generations from the same fixed prompts and sampling settings.
5. Promote only if validation improves and held-out test also improves without a meaningful regression. Otherwise retain step 6500 as the better checkpoint.
6. Publish the candidate and reports to the existing private HF repo under a new path such as `experiments/context-256/`; never overwrite the established step-6500 artifacts.

## Whitespace diagnostic correction
The earlier `\\s{2,}` counter classified ordinary repeated spaces and line breaks as suspicious. The diagnostic now reports tabs and trailing horizontal whitespace separately. No corpus normalization or data rewrite is authorized by that warning.
