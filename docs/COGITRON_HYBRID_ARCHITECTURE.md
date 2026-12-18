# Cogitron Hybrid Encoder–Decoder + Mixture-of-Experts Architecture

Status: Proposed architecture direction (design first; implementation follows staged tests).

## Goal

Build an independently pretrained, general-purpose foundation model owned by the Cogitron project. The long-term architecture is an encoder–decoder Transformer with sparse Mixture-of-Experts (MoE) feed-forward layers. It should support text understanding and conditional generation while remaining testable and affordable at small scale.

This is a design target, not a claim that the current GPT implementation already has these capabilities.

## 1. Core model

Use a T5-style encoder–decoder layout:

- Shared or separately configured token embeddings; begin with shared embeddings and tied output projection where dimensions permit.
- Encoder: bidirectional self-attention.
- Decoder: causal self-attention followed by encoder–decoder cross-attention.
- Pre-normalization with RMSNorm.
- Rotary position embeddings (RoPE) for self-attention; cross-attention positional treatment must be explicitly tested rather than assumed.
- SwiGLU feed-forward networks.
- Residual connections and dropout configurable by model scale.
- PyTorch scaled-dot-product attention initially; use FlashAttention-compatible kernels when hardware and dependency support are verified.
- Decoder KV caching for autoregressive generation.
- Explicit attention masks for padding, encoder visibility, causal decoder visibility, and cross-attention.

## 2. Mixture of Experts

MoE is introduced in feed-forward sublayers, not by routing attention initially.

- A learned router selects top-1 or top-2 experts per token.
- Each expert is an independent SwiGLU feed-forward network.
- Add a load-balancing auxiliary loss and router z-loss.
- Track expert token counts, router entropy, dropped-token rate, and per-expert utilization.
- Use a capacity factor and deterministic fallback/overflow policy.
- Keep a dense feed-forward mode as a baseline and fallback.
- Do not claim sparse compute savings until measured on the target hardware; small GPUs may run dense or grouped expert implementations faster.

Initial experiment: 4 experts, top-1 routing, small capacity factor tuned by measurement. Compare with a parameter-matched dense model. Increase expert count/top-2 only after stable routing and a demonstrated quality/throughput benefit.

## 3. Other architectural features, staged

Core candidates:
- Gated Query Attention (GQA) in decoder self-attention at larger sizes to reduce KV-cache memory.
- Flash / memory-efficient attention kernels when supported.
- SwiGLU feed-forward layers.
- RMSNorm and residual pre-normalization.
- RoPE with tested context extension strategy.
- Tied embeddings where suitable.
- Gradient checkpointing and mixed precision.
- Optional embedding scaling and logit soft-capping only as measured experiments.

Research candidates, not initial requirements:
- Encoder/decoder layer sharing or cross-layer parameter sharing.
- Multi-query attention.
- Sliding-window or local/global attention for long context.
- Retrieval-augmented generation as a separate system component (not hidden inside the base model).
- Multimodal adapters only after text-only model is sound.
- MoE expert specialization analysis; do not hard-code semantic roles for experts.

Avoid stacking every technique at once. Use ablations so each added component has an attributable result.

## 4. Staged model family

### Architecture validation (before a foundation run)
Implement independent encoder, decoder, cross-attention, masks, cache, dense FFN, MoE FFN, router losses, and checkpoint save/load. Test shapes, gradients, causality, padding isolation, generation, and serialization.

### Cogitron 0.1 — dense reference
- Approximately 10–30M parameters.
- Small encoder–decoder Transformer.
- Dense SwiGLU feed-forward blocks.
- Train from random initialization with Cogitron tokenizer and approved corpus.
- Establish loss, throughput, memory, and downstream task baselines.

This dense control is essential: it lets us measure whether MoE helps rather than guessing.

### Cogitron 0.2 — first sparse model
- Approximately 50–100M total parameters (target range, not a fixed commitment).
- Same encoder–decoder backbone.
- Replace selected FFN layers with 4-expert top-1 MoE; compare top-2 only in a separate experiment.
- Evaluate quality, active parameters, total parameters, tokens/sec, memory, router balance, and training stability against a dense control.

### Cogitron 0.5 and later
- Scale depth, width, context, and expert capacity based on measured results.
- Introduce GQA and optimized distributed expert execution when hardware supports it.
- Consider 3B+ sparse models only with multi-GPU infrastructure, reliable data pipeline, and evidence that the sparse design scales.

## 5. Training objectives and data

Pretraining should use a span-corruption / denoising objective suitable for encoder–decoder models (T5-style), with sentinel tokens and a documented corruption policy. Compare against a text-to-text next-token/causal objective on a controlled experiment before locking the recipe.

Training stages:
1. Train Cogitron tokenizer on the approved, deduplicated corpus.
2. General text pretraining with source/license provenance.
3. Continued pretraining on carefully balanced educational, reference, scientific, mathematical, and code data.
4. Supervised instruction tuning using text-to-text input/target examples.
5. Preference/safety tuning only after reliable supervised baselines.

Keep train, validation, and test sources isolated. Never train on benchmark test examples. Maintain dataset manifests, source revisions, license metadata, filtering logs, and deduplication reports.

## 6. Evaluation gates

Every architecture change must be compared against a controlled baseline using:
- Validation loss/perplexity appropriate to the objective.
- Held-out comprehension, summarization, question answering, and generation tasks.
- Factuality and hallucination probes.
- Repetition and output-quality diagnostics.
- Throughput, peak VRAM, total/active parameters, and inference latency.
- For MoE: expert utilization, router entropy, load-balance loss, overflow/drop rate, and routing stability.
- Checkpoint-resume and reproducibility tests.

Do not advance a version because it merely trains successfully. Require a measurable quality or efficiency gain without unacceptable regressions.

## 7. Compute strategy

- Colab CPU: preprocessing, audits, unit tests, and architecture smoke tests.
- Colab GPU: small dense baselines and small MoE experiments only when the available GPU fits.
- No routine Modal CPU usage.
- Larger multi-GPU infrastructure is deferred until measured requirements justify it and the user explicitly approves the cost.
- Save resumable checkpoints to Hugging Face at a rate that respects Hub limits; keep local checkpoint recovery and upload retry behavior.

## 8. Repository migration plan

The current repository contains a GPT-style decoder-only implementation (src/cogitron/model/gpt.py and layers.py) with configurable RoPE/RMSNorm and SDPA. Preserve it as a legacy baseline while adding a separate, clearly named encoder–decoder implementation. Do not silently reinterpret old GPT checkpoints as encoder–decoder checkpoints.

Suggested modules:
- src/cogitron/model/encoder.py
- src/cogitron/model/decoder.py
- src/cogitron/model/cross_attention.py
- src/cogitron/model/moe.py
- src/cogitron/model/seq2seq.py
- configs/cogitron_encdec_small.yaml
- configs/cogitron_encdec_moe_small.yaml

Add tests before changing the production training path. Keep old checkpoints and scripts loadable.

## Decision

Adopt encoder–decoder as the long-term Cogitron backbone and MoE as a planned sparse-FFN capability. Start with a dense encoder–decoder reference, then add and benchmark MoE in the next small model. This staged approach preserves the requested architecture direction while preventing complexity from hiding basic model or data problems.
