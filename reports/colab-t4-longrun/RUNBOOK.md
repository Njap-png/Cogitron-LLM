# Colab T4 long-run continuation (step 1,550 → up to 6,550)

This is a controlled continuation of the existing 21.1M-parameter model. It does
not change the architecture, tokenizer, dataset split, or the existing published
baseline. It archives the step-1,550 native checkpoint before training.

## One-cell execution

Run the full cell from the repository root in the original Colab runtime. The
runtime must still contain `checkpoints/tinystories_t4/latest.pt` and
`data/tinystories/{train,val,test,tokenizer}`.

```python
from google.colab import userdata
import os, subprocess, sys
from pathlib import Path

# Secrets are read by their existing Colab names; never print their values.
os.environ["HF_TOKEN"] = userdata.get("huggingface")
github_token = userdata.get("GITHUB_TOKEN")

repo = Path("/content/Cogitron-LLM")
if not repo.exists():
    raise RuntimeError("Clone Njap-png/Cogitron-LLM into /content/Cogitron-LLM first.")

os.chdir(repo)
branch = "experiment/t4-longrun-6550"
subprocess.run(["git", "fetch", "origin", branch], check=True)
subprocess.run(["git", "switch", "-C", branch, f"origin/{branch}"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[dev]"], check=True)
subprocess.run([sys.executable, "scripts/run_t4_longrun.py", "--additional-steps", "5000"], check=True)

# Push only small JSON/log reports to GitHub; model weights and datasets stay out of Git.
subprocess.run(["git", "add", "reports/colab-t4-longrun"], check=True)
changed = subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode != 0
if changed:
    subprocess.run(["git", "config", "user.name", "Colab Experiment"], check=True)
    subprocess.run(["git", "config", "user.email", "colab-experiment@users.noreply.github.com"], check=True)
    subprocess.run(["git", "commit", "-m", "Add T4 long-run training and evaluation results"], check=True)
    import base64
    auth = base64.b64encode(f"x-access-token:{github_token}".encode()).decode()
    subprocess.run([
        "git", "-c", f"http.extraheader=AUTHORIZATION: basic {auth}",
        "push", "origin", branch
    ], check=True)
else:
    print("No new report changes to commit.")
print("Long-run experiment and report publishing finished.")
```

## Experiment design

- Resume the exact step-1,550 checkpoint, first copying it to
  `checkpoints/baselines/cogitron_tinystories_step1550.pt`.
- Continue for up to 5,000 additional optimizer steps (target step 6,550).
- Keep the proven 4-layer / 192-dimension / 6-head / 128-token architecture.
- Use FP16 on CUDA, batch size 4, AdamW, cosine decay, lower peak learning rate
  (1.5e-4), periodic validation and early stopping.
- Select `best.pt` by validation loss, then report held-out test metrics once.
- Generate three fixed-prompt samples for qualitative comparison.
- Update the existing private Hugging Face model repository only if the best
  checkpoint improves validation loss. The repository ID remains
  `teddyoas/Cogitron-TinyStories-1550`.
- GitHub receives reports only. Checkpoints and dataset files are not committed.

If Colab reports missing files, the original runtime has been reset or the
checkpoint/data paths differ. Do not train from scratch by accident.
