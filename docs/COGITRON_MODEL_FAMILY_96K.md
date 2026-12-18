# Cogitron 96K model family

These are architecture configurations, not claims that every size has been trained or fits a particular GPU. The vocabulary size is 96,001: the 96,000-token BPE vocabulary plus a distinct PAD token. EOS is token ID 0; PAD is ID 96,000. Training code must load the matching tokenizer and derive/verify vocabulary and special-token IDs rather than silently trusting config constants.

| Variant | Width | Encoder/decoder layers | Query heads | KV heads | FFN width | Context limits |
|---|---:|---:|---:|---:|---:|---:|
| Nano | 128 | 2 / 2 | 4 | 2 | 512 | 256 / 256 |
| Small | 256 | 4 / 4 | 8 | 4 | 1,024 | 256 / 256 |
| Base | 512 | 6 / 6 | 8 | 4 | 2,048 | 512 / 512 |
| Medium | 768 | 8 / 8 | 12 | 4 | 3,072 | 1,024 / 1,024 |
| Large | 1,024 | 12 / 12 | 16 | 4 | 4,096 | 1,024 / 1,024 |

## Dense and sparse controls

- Dense configurations are the reference family: `cogitron_96k_nano.yaml`, `small`, `base`, `medium`, and `large`.
- Four-expert top-1 MoE ablations are provided for Nano and Small only. Each MoE run must be compared with its same-size dense control using the same data sample, seed, optimizer budget, and evaluation protocol.
- The current implementation routes the FFN in every encoder and decoder layer when `moe_experts` is nonzero. This increases total parameters and routing work; it is not automatically faster on a small GPU.

## Execution gates

1. Load the 96K tokenizer and assert its actual vocabulary, EOS ID, and PAD ID match the model setup.
2. Run unit/integration checks and a tiny synthetic overfit test with Nano.
3. Run the 64-pair memorization diagnostic with Nano. Inspect generated samples as well as loss and accuracy.
4. Only after Nano passes, run a small dense supervised Nano experiment.
5. Run dense Small only after Nano demonstrates stable learning and memory/throughput have been measured.
6. Run MoE as a separate controlled ablation, not simultaneously with a width/depth change.
7. Base, Medium, and Large are research configurations only until measured hardware capacity, dataset scale, and training budget justify them.

## Important limitations

- A larger vocabulary increases embedding and tied output projection parameters. At width 128, the shared 96,001 × 128 embedding matrix alone has 12,288,128 parameters; at width 256 it has 24,576,256. This is before attention, FFNs, norms, and other layers.
- The Nano and Small configurations are the only initial training targets. Base/Medium/Large are not approved GPU jobs.
- Context length increases memory and attention cost. Longer context is not automatically beneficial for the current short lexical prompt/response dataset.
- These configs use the currently implemented encoder-decoder with RoPE self-attention, GQA, cross-attention, RMSNorm, SwiGLU, and optional top-1 MoE. They do not imply MLA, sliding-window, block-sparse, recurrent memory, retrieval, or multimodal support.
- Never reuse a checkpoint trained with a different tokenizer vocabulary or token-ID mapping.
