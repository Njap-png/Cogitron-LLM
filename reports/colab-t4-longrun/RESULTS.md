# Cogitron TinyStories T4 long-run experiment

- Baseline checkpoint: step 1550
- Training completed through step 6550 (5,000 additional steps)
- Best checkpoint published to Hugging Face: step 6500
- Parameters: 21,100,800
- Hugging Face model: https://huggingface.co/teddyoas/Cogitron-TinyStories-1550
- Published model commit: 6bf04ce5b40c7d395c149a0d8787d26079fdf573

## Evaluation

| Metric | Baseline (step 1550) | Long-run best |
|---|---:|---:|
| Validation loss | 3.82796 | 3.55902 |
| Test loss | 3.91568 | 3.64291 |
| Validation perplexity | 45.97 | 35.13 |
| Test perplexity | 50.18 | 38.20 |
| Validation accuracy | 33.14% | 36.16% |
| Test accuracy | 32.00% | 35.24% |

Validation loss improved by 0.26893 (7.02% relative to baseline); held-out test loss improved by 0.27278 (6.97%). Best checkpoint selection used validation loss; test data was used only for held-out evaluation.

Both evaluations report generalization status pass, with no warnings. The long-run test-to-train loss gap is 0.07340, below the configured 0.5 diagnostic threshold.

## Qualitative generation

The fixed prompts produced partially story-like text, but outputs remain inconsistent, with grammatical and semantic errors, abrupt endings, and weak coherence. This is a research checkpoint, not a production-ready assistant or story generator.

## Reproducibility and artifacts

The experiment used the immutable step-1550 baseline and completed 5,000 additional training steps. Detailed metrics, comparison data, generation samples, training log, and Hugging Face publication log are retained in the private model repository under `experiment-reports/longrun-6550/`.
