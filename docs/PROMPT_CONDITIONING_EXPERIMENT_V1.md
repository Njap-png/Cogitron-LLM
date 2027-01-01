# Cogitron prompt-conditioning experiment v1

This is an opt-in, small supervised-training experiment. It leaves the default
training objective unchanged unless `train.prompt_conditioning_coef` is set
to a positive value.

For each batch, the ordinary teacher-forced response loss is computed using
the correct encoder memory. A second decoder pass uses a cyclically shuffled
encoder memory while retaining each row's decoder inputs and labels.

The auxiliary margin objective is:

```
L_pc = max(0, margin + L(correct prompt, response)
                    - L(shuffled prompt, response))
```

It encourages the correct prompt to reduce response loss relative to a
mismatched prompt. It is a diagnostic-driven hypothesis, not a guaranteed
improvement. The shuffled pass approximately doubles decoder computation for
batches where the option is enabled. It is skipped for batch size one.

Recommended first test:
- Keep the existing small dense architecture and tokenizer fixed.
- Compare coefficient 0.0 (baseline) against 0.02 and 0.05.
- Keep seed, data order, effective batch size, and optimizer budget identical.
- Start with margin 0.2.
- Compare validation response loss, token accuracy, and the correct-vs-shuffled
  loss gap. Also check free-running generation.
- Do not select a setting based on the auxiliary loss alone.

The model returns its existing encoder memory in the forward result so the
trainer can reuse it without running the encoder twice. No checkpoint tensor
shapes change. The feature is off by default and does not alter existing
checkpoints or legacy GPT code.
