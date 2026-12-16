# Targeted mojibake repair audit

This is the next **read-only** step after the marker audit. The first audit found
694/9,500 affected training documents, 19/250 validation documents, and 19/250
test documents, but strict whole-string CP1252/Latin-1 decoding accepted only
165, 5, and 6 documents respectively.

This audit tests a narrower alternative: exact allowlisted substitutions for
the observed UTF-8-as-Windows-1252 sequences (smart quotes, apostrophes, dashes,
ellipsis, and a small set of accented letters). It does not perform a broad
decode, rewrite a dataset, or change a checkpoint.

## Colab

Run from the repository root after fetching this branch:

```python
%cd /content/Cogitron-LLM
!git fetch origin diagnostics/targeted-mojibake-repair-audit
!git checkout -B diagnostics/targeted-mojibake-repair-audit FETCH_HEAD
!pip install -e . -q

!python scripts/audit_mojibake_repair.py \
  --config configs/tinystories-t4-context256.yaml \
  --output reports/story-corpus-quality/targeted-repair-audit.json \
  --samples 30
```

Upload the JSON report to the existing private model repository:

```python
from huggingface_hub import HfApi, get_token
from pathlib import Path

report = Path("reports/story-corpus-quality/targeted-repair-audit.json")
assert report.exists()
token = get_token()
assert token, "Hugging Face login not found"

HfApi(token=token).upload_file(
    path_or_fileobj=str(report),
    path_in_repo="experiment-reports/story-corpus-quality/targeted-repair-audit.json",
    repo_id="teddyoas/Cogitron-TinyStories-1550",
    repo_type="model",
    commit_message="Upload targeted mojibake repair audit",
)
print("SUCCESS: targeted repair audit uploaded")
```

## Decision gate

Review counts, all sampled before/after pairs, and the remaining-marker count
before creating any cleaned dataset. Exact punctuation substitutions are
promising but are not proof that every matching string is corruption. Keep the
original processed splits and checkpoint immutable. If a cleaned version is
approved, write it to a new versioned dataset location with a manifest of
changed row indices and before/after hashes. Preserve the existing validation
and test sets as immutable evaluation references; report results on both the
original and cleaned evaluation data rather than silently replacing them.
