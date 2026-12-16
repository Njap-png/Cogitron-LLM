# Detect and verify mojibake before changing the corpus

The first corpus report contained strings such as \`â€™\`, \`â€œ\` and \`â€\`.
These are common signs of UTF-8 bytes being decoded as Windows-1252. The ordinary
Unicode replacement-character counter will not catch them.

This diagnostic scans the already-processed splits for known signatures and
shows strict, reversible decode previews. It is read-only and never edits data.

## Run in the existing Colab runtime

\`\`\`python
%cd /content/Cogitron-LLM
!git fetch origin diagnostics/mojibake-and-text-corruption-audit
!git checkout -B diagnostics/mojibake-and-text-corruption-audit FETCH_HEAD
!pip install -e . -q

!python scripts/audit_mojibake.py \
  --config configs/tinystories-t4-context256.yaml \
  --output reports/story-corpus-quality/mojibake-audit.json \
  --samples 20
\`\`\`

Upload the result to the existing private HF repository:

\`\`\`python
from pathlib import Path
from huggingface_hub import HfApi, get_token

token = get_token()
assert token, "Hugging Face login not found"
report = Path("reports/story-corpus-quality/mojibake-audit.json")
assert report.exists(), report
HfApi(token=token).upload_file(
    path_or_fileobj=str(report),
    path_in_repo="experiment-reports/story-corpus-quality/mojibake-audit.json",
    repo_id="teddyoas/Cogitron-TinyStories-1550",
    repo_type="model",
    commit_message="Upload mojibake detection audit",
)
print("Uploaded mojibake audit")
\`\`\`

## Decision rules

- If the scan finds no affected documents, investigate whether the displayed
  mojibake was introduced during report serialization or display.
- If it finds affected documents and the strict reversible preview restores
  punctuation correctly, quantify the issue across all splits before planning
  a cleaned corpus.
- Never repair the held-out test split for model tuning. A corrected corpus
  should be a versioned dataset with a documented source, exact repair count,
  before/after examples, and a new split manifest.
- Do not overwrite the current 256 checkpoint or train on an unreviewed corpus.

Once encoding is verified, assess semantic quality separately. The sample stories
show occasional weak logic and repetitive moral endings, but aggregate heuristics
cannot determine how prevalent those issues are. Any filtering should be
conservative, transparent and measured for data loss and topic/length bias.
