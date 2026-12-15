# Cogitron

GPT-style LLM **from scratch in PyTorch** (architecture from *Build a Large Language Model (From Scratch)*), with a **Hugging Face ingestion pipeline**, **RSI**, and an **autonomous evolve loop** that grows the model as validation loss improves. It opens as a **self-updating dashboard**: paste a dataset URL, press ignite, and watch it pretrain, self-improve, and enlarge itself.

**Code:** [github.com/Njap-png/Cogitron-LLM](https://github.com/Njap-png/Cogitron-LLM) · **Weights:** [huggingface.co/teddyoas/Cogitron-LLM](https://huggingface.co/teddyoas/Cogitron-LLM)

## Run it (one command)

```bash
git clone https://github.com/Njap-png/Cogitron-LLM.git
cd Cogitron-LLM
python -m venv .venv          # first time only
.venv\Scripts\activate        # Windows
pip install -e .

cogitron                      # opens http://127.0.0.1:7860/
```

`cogitron` with no subcommand launches the dashboard and opens your browser.
On Windows you can also double-click **`start.bat`** (or run `./start.sh` on Unix).

Already installed? `.venv\Scripts\python.exe -m cogitron` works without activating.

## Dashboard flow

1. **Home** → paste a dataset URL (or click a preset) → **Ignite autopilot**.
   - Accepts Hugging Face dataset pages (`https://huggingface.co/datasets/owner/name`),
     `hf://owner/name`, direct `.txt` / `.jsonl` / `.json` links, or local folders.
   - Automatically ingests → trains → runs RSI → grows the architecture when it improves.
2. **Data** → advanced ingest knobs (max samples, split, text column, tokenizer, train ratio).
3. **Train** → add new pretraining steps on top of the latest checkpoint (the step budget is *new* steps, not a total).
4. **Evolve** → autonomous loop, RSI-only, growth check, stop, and the editable growth policy.
5. **Generate** → sample the newest checkpoint.
6. **Metrics** → live loss curves, parameter-growth chart and run table.

New configs default to RoPE positional embeddings and RMSNorm; legacy configs retain learned embeddings and LayerNorm. Training saves the best validation checkpoint as `best.pt`, supports learning-rate reduction on validation plateaus, and can stop early after repeated non-improving evaluations. Inference uses per-layer KV caching to avoid recomputing prompt tokens at every generation step. Equal-token-length prompts can be generated together with the batch generation API. Run `cogitron evaluate` to measure token-weighted validation loss and perplexity.

Training checkpoints preserve optimizer, precision-scaler, scheduler configuration, and Python/NumPy/PyTorch RNG states for consistent resume. DataLoader workers, pinned memory, persistent workers, and prefetch depth are configurable under `data:`; pinned memory defaults off and persistent workers/prefetch apply only when workers are enabled. CUDA training supports BF16 and FP16 autocast (FP16 uses gradient scaling); model master weights remain FP32. Training metrics are appended to `metrics.jsonl` with rolling train loss, validation loss, learning rate, gradient norm, precision, and throughput.

The dashboard serializes heavyweight jobs atomically, bounds retained job history, and requests cancellation plus a short worker join during shutdown. Dashboard paths are confined to the project directory; dataset URLs must use HTTPS and resolve to public addresses, including after redirects. API request models enforce limits on training budgets, generation lengths, and dataset sizes.

The UI polls `/api/status` and updates itself: parameter counts, layer bars, loss sparkline,
generation timeline and console all refresh while jobs run. When the architecture grows you get a
live toast and the model "organism" pulses. The home run-budget presets also cap RSI sampling per
generation so an ignite stays practical on CPU.

## Self-evolution, without forgetting

When validation loss improves by the configured threshold (`evolve.min_val_loss_improvement`),
`evolve_once` proposes a larger config (width → depth → context), then **transplants the existing
weights** into the larger network (`cogitron/train/grow.py`):

- old weight matrices are copied into the top-left of the new matrices,
- new capacity is initialised with small noise,
- new transformer blocks are seeded from the deepest existing block,
- training resumes from the grown checkpoint instead of restarting from scratch,
- a config that asks for a bigger architecture than the checkpoint is automatically satisfied by transplanting the old weights on resume (the checkpoint is never silently discarded),
- every autonomous generation spends a fresh `train.max_steps` budget on top of the resumed step count, so the loop keeps learning across runs,
- RSI continues from the newest checkpoint with a fresh step budget, and the post-RSI weights are what gets measured and grown,
- numbered checkpoints are pruned (`train.keep_last_checkpoints`) so long autonomous runs stay bounded on disk.

If weight surgery fails, it falls back to a fresh larger model. Caps live in `configs/default.yaml`
under `evolve:` and can be edited live from the Evolve page (`configs/live.yaml` is written).

## Corpus quality and provenance

Run `cogitron data-audit --source data/raw --json-out reports/audit.json` before training. It reports duplicates, empty/short documents, and character-length distribution, and fails when fewer than two unique documents are present. Pass `--license` and `--source-revision` to `cogitron ingest` to record provenance in `data_manifest.json`; missing license metadata is marked `not_recorded`, never assumed permissive.

## CLI quick start

```bash
# Ingest data (HF or local / URL)
cogitron ingest -s hf://wikitext/wikitext-2-raw-v1 --max-samples 2000
cogitron ingest -s https://www.gutenberg.org/cache/epub/11/pg11.txt
cogitron ingest -s data/raw --tokenizer train_bpe

# Continue pretraining (auto-resumes the newest checkpoint)
cogitron train -c configs/default.yaml --new-steps 500
cogitron train --batch-size 4 --lr 1e-4 --device cuda

# Optional CUDA mixed precision (bf16 preferred when supported; fp16 uses loss scaling)
# Set train.dtype to "bfloat16" or "float16" in your YAML config

# RSI + autonomous grow
cogitron rsi --cycles 2
cogitron evolve --once
cogitron evolve --autonomous --max-generations 3

# Generate
cogitron generate -k checkpoints/pretrain/latest.pt -p "Once upon a time" --min-new-tokens 12 --stop-sequence "</|endoftext|>"

# Stream output incrementally
cogitron generate -k checkpoints/pretrain/latest.pt -p "Once upon a time" --stream

# Tune sampling: nucleus probability, repetition penalty, and reproducible seed
cogitron generate -k checkpoints/pretrain/latest.pt -p "Once upon a time" \\
  --top-p 0.9 --repetition-penalty 1.15 --seed 42

# Benchmark generation latency, tokens/sec, and peak device memory
cogitron benchmark -k checkpoints/pretrain/latest.pt -p "Once upon a time" --new-tokens 64

# Evaluate a checkpoint on the processed validation split
cogitron evaluate -k checkpoints/pretrain/latest.pt --dataset data/processed/val

# Compare checkpoints on the same validation data
cogitron evaluate -k checkpoints/pretrain/best.pt --dataset data/processed/val \\
  --compare-checkpoint checkpoints/pretrain/latest.pt

# Inspect parameter count
cogitron info -c configs/default.yaml

# Dashboard explicitly (Host/port/no browser flags)
cogitron dashboard --port 7860
```

## Publish the model to Hugging Face

GitHub hosts the code; **Hugging Face** hosts both the native checkpoint and a standard Transformers export.

```bash
huggingface-cli login                  # first time only
cogitron publish -r teddyoas/Cogitron-LLM
```

Published model: [teddyoas/Cogitron-LLM](https://huggingface.co/teddyoas/Cogitron-LLM).

Each publish exports and uploads:

- `model.safetensors` + `config.json` + `configuration_cogitron.py` + `modeling_cogitron.py` + `generation_config.json` — standard Transformers remote-code model
- tokenizer files at the repository root — `AutoTokenizer.from_pretrained(repo)` works
- `latest.pt`, `latest.json`, `latest.yaml`, `metrics.jsonl` — native Cogitron checkpoint and history
- a generated model card

Load the standard export with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "teddyoas/Cogitron-LLM"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)
```

Options: `-k/--checkpoint`, `--tokenizer-dir`, `--dataset`, `--private`, `-m/--message`.

## Corpus quality safeguards

Ingestion removes exact duplicate documents (including duplicates that differ only
in whitespace) before training and writes the raw/unique document counts, removed
duplicates, character counts, split seed, and split sizes to `ingest_meta.json`.
Train and validation sets are always separate and non-empty. Ingestion fails with
a clear error when fewer than two unique documents are available rather than
silently reusing training documents for validation. Use a representative corpus
with enough documents for a meaningful held-out evaluation; a successful split
alone does not establish dataset quality or model generalization.

## Train on TinyStories

`configs/tinystories.yaml` is a CPU-friendly 4-layer / 192-dim / context-128 recipe. Ingest a capped subset, train, then publish:

```bash
cogitron ingest -s hf://roneneldan/TinyStories -c configs/tinystories.yaml \
  -o data/tinystories --split train --max-samples 50000
cogitron train -c configs/tinystories.yaml
cogitron publish -r teddyoas/Cogitron-LLM \
  -k checkpoints/tinystories/latest.pt \
  --tokenizer-dir data/tinystories/tokenizer \
  --dataset roneneldan/TinyStories
```

## Key API endpoints

| Endpoint | Purpose |
|----------|---------|
| `GET /api/status` | one snapshot: health, live config, params, data, checkpoints, metrics, evolution, jobs |
| `POST /api/autopilot` | ingest (optional URL) → pretrain → RSI → evolve |
| `POST /api/ingest` | URL / HF / local ingestion |
| `POST /api/pretrain` | training with live logs + cancellation |
| `POST /api/evolve` | `{autonomous, max_generations}` growth loop |
| `POST /api/config` | patch the live config (used by the growth-policy editor) |
| `POST /api/jobs/{id}/cancel` | request a safe stop of a running job |
| `POST /api/stop` | stop all loops (writes the STOP flag + cancels jobs) |
| `POST /api/generate` | sample from the newest checkpoint |

## Layout

```
configs/default.yaml       # all hyperparameters + growth policy
configs/tinystories.yaml   # CPU-friendly TinyStories recipe
configs/live.yaml          # written by evolve/autopilot; dashboard uses it automatically
src/cogitron/
  model/                   # attention, blocks, GPT (book Ch. 3–4)
  data/                    # HF/URL ingest + causal dataset (Ch. 2 / HF course)
  train/                   # pretrain (Ch. 5), RSI, evolve, weight-growing transplant
  hf_template/             # Transformers remote-code config + modeling files
  hf_export.py             # checkpoint -> model.safetensors + config + tokenizer
  dashboard/               # FastAPI + live control plane + static UI
  cli.py                   # cogitron [dashboard|ingest|train|rsi|evolve|generate|publish|info]
start.bat / start.sh       # one-click dashboard launchers
```

## Notes

- Default tokenizer is GPT-2 via Hugging Face `transformers` (tiktoken-compatible vocab).
- Ingest writes Arrow datasets under `data/processed/{train,val}`, a tokenizer folder, and RSI prompt seeds.
- The dashboard prefers `configs/live.yaml`, then `data/processed/resolved_config.yaml` (the config that actually produced the checkpoint), then `configs/default.yaml`.
- Checkpoints get a tiny `.json` sidecar (step, parameter count, model shape) so the UI can show the real organism without loading 100+ MB tensors.
- RSI is optional recursive improvement: generate → filter → mix → continue training.
- Long jobs run in background threads with a live log console; cancellation is checked between steps.


### Held-out test split and memory planning

Ingestion now creates deterministic, disjoint `train/`, `val/`, and `test/` datasets. Set `data.train_ratio` and `data.test_ratio` (their sum must be below 1), or pass `--train-ratio` and `--test-ratio`. Evaluate validation and test separately with `cogitron evaluate --checkpoint ... --dataset data/processed/val --test-dataset data/processed/test`. The `info` command also reports analytical parameter and memory estimates; estimates exclude activations and runtime overhead.

 
## Evaluation and generation regression checks

Evaluation reports token-level top-1 and top-5 accuracy alongside loss and perplexity.
Use `summarize_generalization(train_metrics, validation_metrics, test_metrics)` from
`cogitron.evaluation` to inspect held-out loss gaps; warnings are diagnostic, not a
standalone measure of model quality. For repeatable generation checks, keep a fixed
set of prompts and deterministic outputs (for example, greedy decoding with
`temperature=0`) and pass prompt/output cases to `audit_generation_suite` from
`cogitron.generation_quality`. It reports per-case warnings and aggregate counts,
without claiming to score semantic quality.

 
To include the training split in the same report, pass `--train-dataset data/processed/train`.
The CLI then reports train, validation, and optional test metrics plus a configurable
generalization warning threshold (`--max-loss-gap 0.5`). This compares losses from the
same checkpoint and tokenizer; it does not replace checking split leakage or corpus quality.
