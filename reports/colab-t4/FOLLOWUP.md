# Colab T4 experiment follow-up

Run this **inside the same Colab runtime that still contains** `checkpoints/tinystories_t4/latest.pt` and `data/tinystories/`. The checkpoint itself was not committed to GitHub, so a reset runtime cannot resume from the 300-step run using the report branch alone.

## 1. Update the checkout

```bash
!git fetch origin
!git switch fix/t4-experiment-followup
!git pull --ff-only origin fix/t4-experiment-followup
!pip install -e ".[dev]"
```

## 2. Run all follow-up checks

```bash
!python scripts/finalize_colab_t4.py
```

This runs, in order:

1. Baseline train/validation/test evaluation of the 300-step checkpoint.
2. A +50-step resume check (expected final step 350).
3. Evaluation after resume.
4. A further +1,200-step training extension (expected final step 1,550).
5. Final train/validation/test evaluation and a fixed-prompt generation sample.

To skip the longer extension and only verify evaluation/resume/generation:

```bash
!python scripts/finalize_colab_t4.py --extended-steps 0
```

The script writes logs and JSON reports to `reports/colab-t4/`. It fails immediately if the original checkpoint or processed dataset is missing. It does not upload datasets or model weights.

## 3. Push the evidence to this branch

After the script completes:

```bash
!git add reports/colab-t4
!git commit -m "Add Colab T4 evaluation and resume evidence"
!git push origin fix/t4-experiment-followup
```

If Git says there is nothing to commit, check that the report files were generated and that this branch is checked out.

## Important interpretation

The first run showed validation loss falling from 6.0975 at step 50 to 4.6514 at step 300. That is evidence of optimization progress, not proof of generalization or good generated text. Use the held-out test loss, train/validation/test gaps, and generation sample together. The dataset manifest currently has no recorded license or source revision; record those before treating the corpus as production-ready.
