# Cogitron interdisciplinary research map

## Principle

Borrow equations and experimentally established mechanisms from other fields
only when they map to a well-defined learning problem. A metaphor is not
evidence. Every proposed change must have a baseline, an isolated intervention,
a measurable prediction, and a rollback path. Keep the held-out test split
sealed until model selection is complete.

## Candidate research directions

| Field | Relevant established idea | ML translation | First measurable test |
|---|---|---|---|
| Mathematics | Information theory and minimum description length | Reduce unnecessary target uncertainty; compare tokenization and conditional entropy | Validation NLL, token count, rare-token performance |
| Physics | Energy-based systems and stability | Treat logits as scores; monitor gradient/activation norms and training stability | Gradient norm distribution, loss spikes, seed variance |
| Biology | Homeostasis and diversity | Avoid one task family dominating learning; conservative task-family balancing | Per-family validation loss and accuracy |
| Chemistry | Reaction kinetics and rate limitation | Treat optimization as a rate-limited process; inspect learning-rate/gradient response rather than adding chemical metaphors to the loss | Steps-to-target-loss and stability across learning rates |
| Statistics | Calibration and uncertainty | Measure confidence quality, not only top-1 accuracy | NLL, Brier score, ECE and reliability bins |
| Control theory | Feedback and system identification | Tune training from held-out feedback with bounded changes | Pre-registered small sweeps, no adaptive test leakage |
| Computer science | Data structures and algorithmic complexity | Improve attention, batching, and decoding efficiency without changing task semantics | Throughput, memory, exact parity tests |

## Implemented small hypotheses

1. Prompt conditioning margin: correct prompt/response pairs should have lower
   response loss than mismatched prompt/response pairs. Optional coefficient
   defaults to zero. See `PROMPT_CONDITIONING_EXPERIMENT_V1.md`.
2. Task-family balancing: use inverse-square-root training-family frequency
   weights and blend the family-balanced loss with ordinary token loss.
   Optional coefficient defaults to zero.

## Safe experiment order

1. Run unit tests and a tiny forward/backward smoke test.
2. Establish a reproducible baseline with fixed data revision, tokenizer,
   seed, batch size, optimizer and step budget.
3. Test task balancing alone at coefficients 0.1 and 0.25.
4. Test prompt conditioning alone at coefficients 0.02 and 0.05.
5. Keep only changes that improve aggregate validation and do not cause a
   material regression in any task family or free-running generation.
6. Test interactions only after independent effects are measured.
7. Evaluate the held-out test split once, after selection.

## Guardrails

- Do not claim a physics, biology, or chemistry law improves a language model
  without a valid mathematical mapping and controlled evidence.
- Do not combine all auxiliary losses at once; that prevents causal diagnosis.
- Compute sampling weights and normalization statistics from training data
  only. Validation is for model selection; test remains untouched.
- Preserve the existing checkpoint shapes and default objective while
  experiments remain unproven.
- Report wall-clock cost as well as quality. An accuracy gain that doubles
  training cost may not be a useful tradeoff.

## New implemented hypothesis: equal-example risk

Ordinary token-averaged cross-entropy gives a response with 40 target tokens
roughly twice the aggregate gradient weight of a response with 20 tokens,
assuming comparable per-token errors. That may be appropriate for token
prediction, but it can underweight short examples and simple task instances.

The new optional objective first averages token loss within each response,
then averages responses:

```
L_example = (1 / B) * sum_i [
    sum_t(valid_it * CE_it) / sum_t(valid_it)
]
```

The training objective blends this with the existing token-averaged and
optional task-family-balanced objectives using `train.example_balance_coef`,
which defaults to zero. The validation report now includes
`mean_example_loss` alongside the usual token-averaged response loss, so
the effect can be evaluated without relying on the training objective alone.

Test it independently at coefficients 0.1 and 0.2. Keep the tokenizer,
architecture, seed, data order, effective batch size and optimizer budget
fixed. Watch both token-level NLL and mean-example loss: improving one while
substantially worsening the other is not an automatic win.
