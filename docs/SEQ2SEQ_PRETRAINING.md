# Encoder-decoder pretraining

Cogitron's encoder-decoder model uses a separate pretraining pipeline from the
legacy GPT causal-LM trainer. The initial objective is T5-style span
corruption: contiguous token spans are replaced with sentinel tokens in the
source, and the decoder predicts the removed spans in order.

## Prerequisites

1. Run the existing ingest pipeline so `data/processed/tokenizer`,
   `data/processed/train`, and `data/processed/val` exist.
2. Keep the tokenizer used by the GPT baseline unchanged. The seq2seq trainer
   adds sentinel tokens to an in-memory copy and writes the expanded tokenizer
   under the configured output directory.
3. Use the dense configuration first. The MoE configuration is an experiment,
   not the default.

## Run a short CPU smoke test

Copy `configs/seq2seq_pretrain.yaml` to a temporary config and reduce:
- `model.emb_dim` to 32, `model.n_heads` to 4
- encoder/decoder layers to 1
- `model.ffn_dim` to 64
- source/target lengths to 64
- `train.batch_size` to 1, `train.grad_accum_steps` to 1
- `train.max_steps` to 2, `train.eval_every` to 1, `train.save_every` to 1
- set a distinct temporary `train.output_dir`

Then run:

```bash
python -m cogitron.train.seq2seq_pretrain --config configs/your_seq2seq_smoke.yaml
```

The smoke test should complete forward/backward, validation, generation helper
coverage, and checkpoint writing before any longer run is considered.

## First controlled GPU experiment

Use `configs/seq2seq_pretrain.yaml` on a Colab GPU only after CI and the CPU
smoke test pass. Start with a small step budget and record validation loss,
tokens/second, peak memory, and checkpoint reload behavior. Do not assume the
MoE variant is better: compare it against the dense model using the same data,
tokenizer, seed, and effective token budget.

## Tokenizer and checkpoint contract

- `data.sentinel_tokens` lists strings that the trainer registers as special
  tokens. Their resulting IDs are written into each checkpoint.
- The model vocabulary size is read after sentinel registration.
- The expanded tokenizer is saved at `<output_dir>/tokenizer`.
- `latest.pt` is the resumable checkpoint; `best.pt` tracks the lowest
  observed validation loss.
- Existing GPT checkpoints and `cogitron.train.pretrain` are unchanged.

This is a correctness-first reference trainer. It currently uses ordinary
PyTorch attention, greedy reference generation without a KV cache, and
single-process training. Distributed training, optimized attention kernels,
and decoder caching are later milestones.
