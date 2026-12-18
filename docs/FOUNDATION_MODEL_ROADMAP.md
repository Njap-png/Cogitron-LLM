# Cogitron Foundation Model Roadmap

## Direction

Cogitron's long-term objective is an independently pretrained, general-purpose foundation model. We will scale gradually and keep each stage gated by data quality, measured training efficiency, evaluation, and available budget.

"Independent" means that the base model is initialized from random weights and trained on a documented corpus with a Cogitron-owned tokenizer and reproducible training recipe. It does not mean that we must reimplement every upstream library.

## Current status

- The repository already contains a PyTorch decoder-only Transformer, RoPE, RMSNorm, a trainable byte-level BPE tokenizer, causal language-model pretraining, checkpoint/resume, evaluation, generation, and Hugging Face export.
- The existing lexical SFT experiment is separate from foundation pretraining. It is useful as a specialist experiment but is not the Cogitron foundation base.
- The lexical SFT output repository contains `training/colab_checkpoint.pt` (253,083,289 bytes). The accompanying `training/colab_run_metadata.json` currently reports step 5,500; the last training log available to the team reported a verified checkpoint at step 11,300. Treat the binary checkpoint as authoritative only after loading it and checking its embedded step and provenance. Never overwrite it during this verification.
- Do not access the lexical held-out test split during training or model selection.

## Model progression

| Generation | Approximate parameters | Purpose | Promotion gate |
|---|---:|---|---|
| 0.1 | 10–30M | First random-init general-language model | Stable training, clean data manifest, held-out loss and generation report |
| 0.2 | 50–100M | Better language coverage and longer context | Clear improvement over 0.1 on fixed evaluations |
| 0.5 | 150–300M | Broader domains and stronger capability | Data and compute scaling demonstrated |
| 1.0 | 500M–1B | First substantial foundation release | Reproducible training, broad benchmarks, safety and deployment review |
| 2.0+ | 3B+ | Larger independent generations | Distributed training and a separately approved compute budget |

Parameter ranges are targets, not release promises. Do not scale solely because training loss decreases.

## Foundation v0.1 baseline

The initial config is `configs/foundation-v0.1.yaml`.

- Decoder-only causal Transformer, 6 layers, width 256, 8 attention heads, context 512.
- RoPE and RMSNorm.
- Trainable byte-level BPE tokenizer, target vocabulary 16,000; the training pipeline sets the model vocabulary to the actual tokenizer vocabulary.
- Random initialization; no pretrained model weights.
- FP16 mixed precision on supported CUDA hardware, with gradient accumulation.
- 25,000 optimizer steps as an initial upper budget, not a claim that this reaches a particular token target. Measure actual tokens/second and tokens seen, then revise the budget.
- RSI and automatic architecture growth disabled for the baseline. Synthetic self-generated text must not silently enter the pretraining corpus.

This baseline intentionally uses the repository's existing GELU feed-forward block. SwiGLU, grouped-query attention, tied embeddings, and other architectural changes should be introduced as separately tested experiments, not mixed into the first baseline.

## Data policy and corpus stages

Every source must have a recorded dataset ID or URL, immutable revision/snapshot, license and permitted-use notes, text column, language, processing steps, deduplication statistics, and split manifest. Publicly downloadable does not automatically mean unrestricted or commercially reusable.

1. **Lexical specialist corpus:** Keep quality-v3 isolated for lexical experiments and task-specific fine-tuning.
2. **General-language corpus:** Curate diverse, high-quality prose, reference text, educational content, and public-domain or clearly licensed books.
3. **Technical corpus:** Add science, mathematics, and code only after source-level license and quality review.
4. **Instruction corpus:** Build a separate post-training collection for instructions, multi-turn conversation, tool use, and structured output.

Deduplicate before splitting. Split at document/source-group level where possible to reduce leakage. Keep validation and test material isolated. Do not tokenize or train on test data when building the training corpus.

Do not begin a large corpus ingest until the source list and license review are approved and recorded in a manifest.

## Training stages

1. Corpus audit and provenance review.
2. Train and save the Cogitron BPE tokenizer on training text only.
3. Initialize the model from random weights.
4. Run a short smoke test; verify finite loss, checkpoint save/resume, and inference.
5. Run the baseline pretraining budget with periodic validation and checkpoints.
6. Evaluate on a fixed held-out general-language test set and capability probes.
7. Run error analysis and compare controlled experiments.
8. Only then expand data, context, parameter count, or compute.
9. Perform supervised instruction tuning and preference optimization as distinct post-training stages.

## Compute and cost controls

- Colab CPU: tests, audits, metadata and preprocessing only.
- Colab GPU: current lexical experiment and small v0.1 trials where memory and session limits permit.
- Modal or other paid GPU infrastructure: only for explicitly approved training jobs after throughput and cost estimates.
- No paid GPU jobs or paid CPU jobs are started without explicit approval.
- Keep checkpoints resumable and upload cadence conservative; record checkpoint step in metadata only after the checkpoint upload has been verified.
- Measure throughput, peak VRAM, tokens processed, wall time, and estimated cost for every run.

## Evaluation and release gates

Every release candidate must include:
- Exact source commit, config, tokenizer revision, dataset revisions, licenses, and split manifest.
- Training tokens, optimizer steps, wall time, hardware, precision, and checkpoint lineage.
- Held-out token-weighted loss and perplexity.
- Fixed language, knowledge, comprehension, reasoning, and generation evaluations appropriate to the model size.
- Repetition/coherence checks and known limitations.
- Model loading and inference smoke tests.
- Model card, license review, safety review, and reproducibility instructions.

A successful training run is not, by itself, evidence of model quality.

## Immediate execution order

1. Verify the embedded global step and provenance of the existing lexical checkpoint without modifying it.
2. Resume or conclude the lexical SFT experiment, then evaluate its held-out test split once training is complete.
3. Audit the existing model and tokenizer implementation; add targeted tests before architecture changes.
4. Approve a documented, clearly licensed general-language source manifest.
5. Ingest a small representative corpus with a three-way document-level split and train the Cogitron tokenizer.
6. Run the v0.1 smoke test on available Colab GPU.
7. Review results and measured throughput before approving the full v0.1 budget.
