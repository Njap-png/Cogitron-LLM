# Cogitron Unified Hybrid Foundation Architecture

Status: Long-term architecture blueprint. Design is adopted; implementation is staged and must pass tests and ablations before each capability becomes part of a trained release.

## Vision

Build an independently pretrained, general-purpose Cogitron foundation model that can understand and generate text, retrieve information, and later process images, audio, video, and structured inputs. The system combines compatible Transformer families and techniques through modular pathways. It does not force every architecture into every layer.

The central text backbone is an encoder–decoder Transformer. Encoder-only, decoder-only, MoE, sparse/local attention, recurrent memory, hierarchical processing, retrieval, and multimodal encoders are complementary modules or experimental pathways.

This is a target design, not a claim that the current GPT implementation already supports these capabilities.

## 1. Unified system architecture

### A. Shared representation and encoder pathways

- Main text encoder: bidirectional self-attention, suitable for understanding, classification, semantic representations, and conditioning generation.
- Optional specialized encoder-only heads/adapters: pooling and task heads for embeddings, classification, reranking, and discriminative tasks.
- Modality encoders added later:
  - Vision Transformer-style image patch encoder.
  - Audio/speech encoder using convolutional or patch/token front ends plus Transformer blocks.
  - Video pathway based on frame/clip tokens and temporal attention.
  - Structured-data adapters for tables and other typed inputs.
- Project modality representations into a compatible shared latent/token space using learned adapters and explicit modality/type embeddings.

### B. Main encoder–decoder text backbone

Use a T5/BART-inspired text-to-text design:

- Encoder: bidirectional self-attention.
- Decoder: causal self-attention, followed by cross-attention to encoder and optional retrieved/multimodal memory.
- RMSNorm pre-normalization, residual connections, configurable dropout.
- SwiGLU feed-forward networks.
- RoPE for self-attention initially; explicitly test positional treatment in cross-attention.
- PyTorch scaled-dot-product attention first; optimized kernels when supported and verified.
- Explicit padding, causal, cross-attention, and modality masks.
- Decoder KV cache for autoregressive generation.
- Shared embeddings/tied output projection where dimensions and tokenizer design permit.

This is the primary general-purpose text-to-text path. It supports understanding through the encoder and generation through the decoder.

### C. Decoder-only pathway

- Preserve the existing GPT implementation as a decoder-only baseline and compatibility pathway.
- Use causal language modeling for controlled comparisons, continuation, and possible specialized generation experiments.
- Do not silently reinterpret existing GPT checkpoints as encoder–decoder checkpoints.
- A future unified release may share token embeddings, selected representations, or pretrained components only after explicit compatibility tests.

### D. Dense and Mixture-of-Experts feed-forward layers

Support both dense and sparse FFN blocks:

- Dense SwiGLU FFN remains the reference and fallback.
- MoE FFNs use a learned router and independently parameterized SwiGLU experts.
- Start with top-1 routing and 4 experts in selected FFN layers; evaluate top-2 separately.
- Add load-balancing auxiliary loss and router z-loss.
- Track expert token counts, router entropy, expert utilization, overflow/drop rate, and routing stability.
- Define capacity factor and deterministic overflow/fallback behavior.
- Keep attention dense initially; do not route attention until there is evidence and a clear design.
- Compare quality, active/total parameters, throughput, memory, and stability against dense controls. MoE is not assumed to be faster on a small GPU.

### E. Attention family: selectable per layer

Implement attention behind a common interface so alternatives can be benchmarked without rewriting the model:

- Standard multi-head attention: correctness/reference implementation.
- Grouped-query attention (GQA): preferred decoder optimization as scale grows.
- Multi-query attention (MQA): smaller KV cache option to benchmark.
- Multi-head latent attention (MLA): research option for larger-scale memory/compute trade-offs.
- Full bidirectional attention: encoder.
- Causal attention: decoder.
- Cross-attention: decoder to encoder, retrieved memory, and modality tokens.
- Sliding-window/local attention: local context at long sequence lengths.
- Global + local attention: selected global tokens/layers for document-level information.
- Block-sparse attention: structured sparse patterns where they suit data.
- Linear attention: experimental alternative; only retain if quality and scaling results justify it.
- Flash/memory-efficient kernels: execution optimization, not a different model family.

Do not enable all attention types simultaneously. Choose per-layer patterns from measured ablations.

### F. Long-context, recurrent, and hierarchical processing

Combine three complementary strategies:

1. Hierarchical processing: split long documents into chunks, encode chunks, then aggregate chunk representations and decode from the aggregate.
2. Recurrent memory: carry selected hidden-state or learned memory tokens between chunks/documents, with explicit reset and masking rules.
3. Local/global attention: use local windows for most tokens and limited global communication for document-wide context.

Transformer-XL-style recurrence and other memory mechanisms are experimental designs. Test memory leakage, chunk-boundary behavior, retrieval accuracy, and long-context degradation before release.

### G. Retrieval-augmented generation

RAG is a system around the model, not a replacement for the Transformer backbone:

- Build a separate document ingestion, chunking, embedding, indexing, and retrieval pipeline.
- Pass retrieved passages to the encoder or a dedicated memory cross-attention interface.
- Preserve source identifiers and support grounded answers/citations in applications.
- Evaluate with retrieval disabled and enabled to separate model knowledge from retrieval benefit.
- Keep retrieval optional so the base model can run independently.

## 2. Multimodal expansion

Text-only capability comes first. Later add modality-specific front ends and adapters:

- Images: ViT-style patch encoder and image-to-text / text-to-image-conditioning experiments.
- Audio: speech/audio encoder, transcription, audio understanding, and later speech generation through a separate decoder/vocoder pathway.
- Video: frame sampling or patch tokens plus temporal attention and memory.
- Cross-modal fusion: shared latent tokens and cross-attention rather than assuming all modalities have identical token statistics.
- Structured inputs: typed embeddings/adapters for tables and other structured data.

Multimodal modules must have their own licensed datasets, alignment objectives, evaluation sets, and ablations. Do not claim video or audio capability from text-only training.

## 3. Other composable mechanisms

Research candidates to test individually:

- Parameter sharing across layers or encoder/decoder blocks.
- Universal/recurrent depth and adaptive computation.
- Hierarchical routing and expert specialization analysis.
- Embedding scaling and logit soft-capping.
- Learned memory tokens and latent bottlenecks.
- Context extension strategies for RoPE.
- Distillation and model compression after a capable teacher exists.
- Quantization for deployment, not as a substitute for sound pretraining.

These are options, not mandatory features. Keep the implementation modular and preserve simple reference paths.

## 4. Staged model family and releases

### Stage 0 — architecture validation

Before large training, implement and test:

- Tokenizer and special-token contract.
- Encoder, decoder, cross-attention, masks, and generation cache.
- Dense FFN and MoE FFN/router/losses.
- Configurable attention interface with standard MHA first.
- Checkpoint save/load and exact resume.
- Tiny synthetic overfit test, gradient tests, causality tests, padding-isolation tests, and generation tests.
- Basic throughput/VRAM benchmark.

### Cogitron 0.1 — dense text reference

- Target scale: approximately 10–30M parameters.
- Small encoder–decoder with dense SwiGLU FFNs.
- RMSNorm, RoPE where appropriate, standard SDPA attention.
- Train from random initialization on approved, deduplicated data.
- Establish quality, throughput, memory, and task baselines.

### Cogitron 0.2 — sparse experiment

- Target range: approximately 50–100M total parameters, subject to measured feasibility.
- Same tested encoder–decoder backbone.
- Replace selected FFNs with 4-expert top-1 MoE.
- Run dense control and sparse experiment on comparable data/tokens.
- Evaluate top-2 only as a separate experiment.

### Cogitron 0.3 — attention and context experiments

- Compare MHA, GQA, and MQA.
- Compare full attention with local/global and block-sparse patterns.
- Prototype hierarchical chunking and recurrent memory.
- Only adopt variants that improve the intended quality/efficiency metric.

### Cogitron 0.4 — retrieval and task capabilities

- Add optional RAG ingestion/retrieval and grounded generation.
- Expand text-to-text instruction tuning, tool-use formats, and task heads.
- Evaluate retrieval-augmented and standalone behavior separately.

### Cogitron 0.5 — multimodal research

- Add image and audio encoders/adapters as separate experimental branches.
- Validate modality alignment and cross-attention.
- Video and speech generation follow only when data, compute, and evaluations are ready.

### Later scaling

- Scale depth, width, context, and experts based on measured results.
- Add distributed expert parallelism and optimized kernels only when hardware justifies them.
- Multi-billion-parameter training requires a proven data pipeline, multi-GPU infrastructure, reproducible training, and explicit cost approval.

## 5. Pretraining and data strategy

For the main encoder–decoder, begin with a span-corruption/denoising objective: corrupt input spans and train the decoder to reconstruct target spans using documented sentinel tokens and masks. Compare it with a controlled causal/text-to-text objective before locking the recipe.

Training stages:
1. Train and validate the Cogitron tokenizer on approved data.
2. General text pretraining with provenance and license checks.
3. Continued pretraining on balanced educational, reference, scientific, mathematical, and code data.
4. Supervised instruction tuning using explicit encoder input/decoder target pairs.
5. Preference and safety tuning only after reliable supervised baselines.
6. Modality-specific alignment stages only when multimodal branches are introduced.

Maintain dataset manifests, source/license metadata, revisions, deduplication reports, filtering logs, and held-out evaluation isolation. Never train on benchmark test data.

## 6. Evaluation gates

Every capability must pass unit, integration, and controlled quality tests.

General:
- Objective-appropriate validation loss.
- Held-out comprehension, summarization, QA, generation, and instruction-following tasks.
- Factuality, hallucination, repetition, and robustness probes.
- Throughput, latency, peak VRAM, total/active parameters, and checkpoint size.
- Reproducibility, checkpoint resume, and inference correctness.

MoE:
- Expert utilization, router entropy, load-balance loss, overflow/drop rate, and routing stability.

Long context/memory:
- Retrieval across chunk boundaries, position sensitivity, memory reset/isolation, and degradation versus context length.

RAG:
- Retrieval recall/precision, grounded answer quality, citation correctness, and no-retrieval control.

Multimodal:
- Separate image/audio/video task metrics and cross-modal alignment tests.

A version advances only when it demonstrates a measurable gain without unacceptable regressions. Successful training alone is not a release gate.

## 7. Compute and cost policy

- Colab CPU: preprocessing, audits, unit tests, and lightweight smoke tests.
- Colab GPU: small dense and MoE experiments when the available GPU fits.
- Avoid routine Modal CPU use.
- No paid compute or large multi-GPU training without explicit user approval.
- Save resumable checkpoints and use Hub upload retry/backoff; preserve a recoverable local checkpoint.

## 8. Repository migration

The current repository contains a GPT-style decoder-only implementation with configurable RoPE/RMSNorm and SDPA. Preserve it as a legacy baseline. Add the new architecture in separate modules and keep old checkpoints/scripts loadable.

Suggested modules:
- `src/cogitron/model/encoder.py`
- `src/cogitron/model/decoder.py`
- `src/cogitron/model/cross_attention.py`
- `src/cogitron/model/moe.py`
- `src/cogitron/model/attention.py`
- `src/cogitron/model/memory.py`
- `src/cogitron/model/hierarchical.py`
- `src/cogitron/model/seq2seq.py`
- `src/cogitron/modalities/vision_encoder.py` (later)
- `src/cogitron/modalities/audio_encoder.py` (later)
- `src/cogitron/retrieval/` (later)
- `configs/cogitron_encdec_small.yaml`
- `configs/cogitron_encdec_moe_small.yaml`

Do not replace the existing production training path until the new model, objective, data collator, evaluation, checkpointing, and inference interfaces are tested end-to-end.

## Architecture decision

Adopt a modular unified Transformer system with an encoder–decoder text backbone, optional encoder-only task heads, a preserved decoder-only baseline/pathway, dense and MoE FFNs, selectable attention mechanisms, long-context memory/hierarchy, optional retrieval, and later multimodal encoders.

The first implementation is deliberately much smaller: a dense encoder–decoder reference. Add MoE, alternative attention, memory, retrieval, and modalities in measured stages. This is how Cogitron can combine the breadth of Transformer research without making the first model untrainable or impossible to debug.
