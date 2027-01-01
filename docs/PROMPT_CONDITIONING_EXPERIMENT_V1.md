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

## Cross-disciplinary hypothesis: task-family balance v1

A second small, opt-in experiment applies a conservative inverse-square-root
frequency correction across the task families already inferred from prompts.
This is inspired by established ideas in multi-task learning (avoid domination
by a high-volume task), information theory (preserve signal from less frequent
task categories), and ecological diversity (avoid optimizing only the most
abundant category). These are mathematical analogies, not claims that a neural
network literally behaves like an ecosystem or physical chemical system.

For family f with N_f eligible training examples and total N, the raw weight is

```
w_f = (N_f / N)^(-1/2)
```

Within a batch, token losses are averaged within each represented family, then
combined using these weights. The optional objective is

```
L = (1 - alpha) * L_token + alpha * L_family_balanced
```

where `train.task_balance_coef` is alpha in [0, 1] and defaults to 0. The
family counts are computed from the training dataset only; validation and test
labels are not used to set weights. This is a controlled hypothesis, not a
guaranteed gain. It can increase variance for very small families, so compare
alpha 0.0, 0.1 and 0.25 on identical small runs and inspect per-family
validation loss and token accuracy, not only the aggregate score.

Do not turn on task balancing and prompt conditioning in the same first
comparison. Test one factor at a time, then test their interaction only if
either shows a repeatable benefit. No new model parameters or checkpoint
shape changes are introduced.
