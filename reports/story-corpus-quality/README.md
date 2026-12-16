# Actual TinyStories corpus quality audit

This read-only audit inspects the text that was actually used to train Cogitron.
It samples length-stratified and deterministic random documents from train,
validation and test, and reports document statistics plus raw text excerpts for
human review. It does not download datasets, alter checkpoints or start training.

## Run in the existing Colab T4 runtime

Always update from the repository first:

```bash
%cd /content/Cogitron-LLM
!git fetch origin
!git fetch origin diagnostics/story-corpus-quality-audit
!git checkout -B diagnostics/story-corpus-quality-audit FETCH_HEAD
!pip install -e . -q
!python scripts/audit_story_corpus_quality.py \
  --config configs/tinystories-t4-context256.yaml \
  --output reports/story-corpus-quality/corpus-audit.json \
  --samples-per-split 12
```

The script expects the existing local artifacts at:
- `data/tinystories/tokenizer`
- `data/tinystories/train`
- `data/tinystories/val`
- `data/tinystories/test`

No checkpoint is needed. It reads each split and writes 12 examples per split,
including short, middle, long and deterministic random documents.

## Publish the report to the existing private Hugging Face model repo

Use the cached Hugging Face login in the Colab session; do not print or paste
tokens:

```python
from huggingface_hub import HfApi, get_token
from pathlib import Path

token = get_token()
assert token, "No cached Hugging Face token is available"
api = HfApi(token=token)
report = Path("reports/story-corpus-quality/corpus-audit.json")
assert report.exists(), report
api.upload_file(
    path_or_fileobj=str(report),
    path_in_repo="experiment-reports/story-corpus-quality/corpus-audit.json",
    repo_id="teddyoas/Cogitron-TinyStories-1550",
    repo_type="model",
    commit_message="Upload actual TinyStories corpus quality audit",
)
print("Uploaded corpus quality audit")
```

## How to interpret it

The aggregate indicators (sentence lengths, lexical variety, punctuation,
duplicate sentences and replacement characters) are triage signals only.
They are not a grammar or narrative-coherence score. The sampled raw stories
are the important evidence: review whether they are grammatical, complete,
age-appropriate, logically ordered and consistent about characters/events.

Do not tune against the test examples. Use train and validation samples to
diagnose corpus problems; preserve test for final checkpoint evaluation.
Do not change the tokenizer, EOS handling, objective, or training corpus until
the actual examples establish a concrete defect.

## Path to context 512

Keep the 256 checkpoint unchanged while this audit is reviewed. If the corpus
looks sound, the next model-quality step should be a controlled 256-context
continuation/fine-tuning experiment with a justified schedule and a fixed,
human-reviewed prompt suite. Evaluate it against the current 256 checkpoint
using identical prompts, decoding settings and held-out loss.

Only after that should we run a separate 512-context experiment. It should
start from the best verified 256 checkpoint, preserve tokenizer/data/objective,
and use a matched token budget (not the same number of optimizer steps).
Measure held-out loss, memory/throughput, and human-rated story quality.
Keep both 256 and 512 checkpoints until 512 demonstrates a repeatable gain.
