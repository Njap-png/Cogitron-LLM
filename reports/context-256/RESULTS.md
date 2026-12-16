# Context-256 experiment results

Date: 2026-12-16

## Training

- Starting checkpoint: context-128 best checkpoint at step 6500.
- Target context length: 256.
- Completed step: 9000 (2,500 continuation steps).
- Parameters: 21,125,376.
- Final training progress output loss: 3.5240.
- Output directory: `checkpoints/tinystories_t4_context256`.
- Saved checkpoint reported by training: `latest.pt`.

## Evaluation

Both checkpoints were evaluated with the same tokenizer, validation split, test split, and evaluation command.

| Metric | Context 128, step 6500 | Context 256, step 9000 |
|---|---:|---:|
| Validation loss | 3.55902475 | 3.46909513 |
| Validation perplexity | 35.12892 | 32.10768 |
| Validation accuracy | 36.1635% | 37.3016% |
| Test loss | 3.64290661 | 3.55381489 |
| Test perplexity | 38.20272 | 34.94638 |
| Test accuracy | 35.2401% | 36.2437% |

Context-256 reduced validation loss by approximately 2.53% and test loss by approximately 2.45% relative to the context-128 checkpoint. The test loss gap versus training loss was 0.0741; the configured generalization check passed with no warnings.

Note: the comparison is between the context-256 latest checkpoint at step 9000 and the context-128 best checkpoint at step 6500. The two checkpoints have different training histories. Both were evaluated on the same held-out split.

## Generation quality review

Three fixed prompts were generated from both checkpoints using temperature 0.8, top-k 50, 120 maximum new tokens, and seed 42.

Qualitative observations:
- Context-256 produced a somewhat more coherent opening for the village prompt.
- The little-dog prompt remained incoherent and lost narrative continuity.
- The mysterious-box prompt remained illogical; both models shared several awkward phrases.
- Context-256 has not solved the original story-coherence problem.
- Some generated output included malformed quotation characters; investigate decoding/log encoding before attributing this to model weights.

## Decision

Context-256 is the current best research checkpoint by held-out loss/perplexity among these two candidates. It is not approved as a production-quality story generator. Retain the context-128 checkpoint and do not overwrite the existing Hugging Face model until the context-256 checkpoint and full evaluation artifacts are safely published and generation-quality work continues.

## Next work

1. Preserve and publish the context-256 checkpoint as a versioned candidate, not as an unqualified production promotion.
2. Save the full evaluation JSON and generation comparison text in the experiment report archive.
3. Investigate generation coherence, EOS behavior, prompt continuation, and malformed quotation output.
4. Review the training data formatting and sampling/evaluation setup before changing the objective or corpus.
