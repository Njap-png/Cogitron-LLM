"""Run a controlled continuation of the published 1,550-step TinyStories model.

The baseline checkpoint is archived before training. The run writes reports only;
large checkpoints and datasets remain in the Colab runtime / Hugging Face.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SOURCE = ROOT / "checkpoints/tinystories_t4/latest.pt"
BASELINE_ARCHIVE = ROOT / "checkpoints/baselines/cogitron_tinystories_step1550.pt"
TOKENIZER = ROOT / "data/tinystories/tokenizer"
TRAIN = ROOT / "data/tinystories/train"
VAL = ROOT / "data/tinystories/val"
TEST = ROOT / "data/tinystories/test"
CONFIG = ROOT / "configs/tinystories-t4-longrun.yaml"
OUTPUT = ROOT / "checkpoints/tinystories_t4_longrun"
REPORTS = ROOT / "reports/colab-t4-longrun"


def run_logged(name: str, command: list[str], *, parse_json: bool = False) -> dict | str:
    REPORTS.mkdir(parents=True, exist_ok=True)
    log_path = REPORTS / f"{name}.log"
    print(f"\n=== {name} ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=1,
        )
        assert process.stdout is not None
        captured: list[str] = []
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            captured.append(line)
        code = process.wait()
    output = "".join(captured)
    if code:
        raise RuntimeError(f"{name} failed (exit {code}); inspect {log_path}")
    if parse_json:
        start = output.find("{")
        if start < 0:
            raise RuntimeError(f"{name} did not emit JSON")
        result = json.loads(output[start:])
        (REPORTS / f"{name}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return result
    return output


def evaluate(name: str, checkpoint: Path) -> dict:
    return run_logged(
        name,
        [
            "cogitron", "evaluate", "--checkpoint", str(checkpoint),
            "--dataset", str(VAL), "--train-dataset", str(TRAIN),
            "--test-dataset", str(TEST), "--tokenizer-dir", str(TOKENIZER),
            "--batch-size", "4", "--device", "cuda",
        ],
        parse_json=True,
    )


def checkpoint_step(path: Path) -> int:
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("step"), int):
        raise RuntimeError(f"Invalid native checkpoint: {path}")
    return payload["step"]


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--additional-steps", type=int, default=5000)
    parser.add_argument("--skip-publish", action="store_true")
    args = parser.parse_args()
    if args.additional_steps < 500:
        parser.error("--additional-steps must be at least 500")
    REPORTS.mkdir(parents=True, exist_ok=True)

    required = [BASELINE_SOURCE, TOKENIZER / "cogitron_tokenizer.json",
                TRAIN, VAL, TEST, CONFIG]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required original Colab artifacts are missing:\n" + "\n".join(missing)
            + "\nUse the same Colab runtime that contains the step-1550 checkpoint and data."
        )
    baseline_step = checkpoint_step(BASELINE_SOURCE)
    if baseline_step != 1550:
        raise RuntimeError(
            f"Expected untouched step-1550 baseline, found step {baseline_step}. "
            "Do not overwrite the published baseline."
        )

    BASELINE_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if BASELINE_ARCHIVE.exists():
        if checkpoint_step(BASELINE_ARCHIVE) != 1550:
            raise RuntimeError(f"Baseline archive exists but is not step 1550: {BASELINE_ARCHIVE}")
    else:
        shutil.copy2(BASELINE_SOURCE, BASELINE_ARCHIVE)
    print(f"Archived immutable baseline: {BASELINE_ARCHIVE}", flush=True)

    baseline = evaluate("evaluation_baseline_step1550", BASELINE_ARCHIVE)
    target_step = baseline_step + args.additional_steps
    run_logged(
        "longrun_training",
        [
            "cogitron", "train", "--config", str(CONFIG),
            "--new-steps", str(args.additional_steps),
            "--device", "cuda", "--batch-size", "4",
            "--lr", "0.00015", "--resume", str(BASELINE_ARCHIVE),
            "--output-dir", str(OUTPUT),
        ],
    )
    best_checkpoint = OUTPUT / "best.pt"
    latest_checkpoint = OUTPUT / "latest.pt"
    if not best_checkpoint.exists() or not latest_checkpoint.exists():
        raise RuntimeError("Training ended without best.pt and latest.pt checkpoints.")
    actual_step = checkpoint_step(latest_checkpoint)
    if actual_step <= baseline_step:
        raise RuntimeError(f"Training did not advance beyond baseline step {baseline_step}.")
    final = evaluate("evaluation_longrun_best", best_checkpoint)

    prompts = [
        "Once upon a time, in a small village",
        "The little dog woke up one morning",
        "A curious child found a mysterious box",
    ]
    samples = []
    for index, prompt in enumerate(prompts, start=1):
        generated = run_logged(
            f"generation_sample_{index}",
            [
                "cogitron", "generate", "--checkpoint", str(best_checkpoint),
                "--tokenizer-dir", str(TOKENIZER), "--prompt", prompt,
                "--max-new-tokens", "120", "--temperature", "0.8",
                "--top-k", "50", "--seed", str(100 + index), "--device", "cuda",
            ],
        )
        samples.append({"prompt": prompt, "output": generated.strip()})

    baseline_val = float(baseline["validation"]["loss"])
    final_val = float(final["validation"]["loss"])
    baseline_test = float(baseline["test"]["loss"])
    final_test = float(final["test"]["loss"])
    summary = {
        "baseline_step": baseline_step,
        "latest_training_step": actual_step,
        "requested_additional_steps": args.additional_steps,
        "best_checkpoint": str(best_checkpoint),
        "baseline": {
            "validation_loss": baseline_val, "test_loss": baseline_test,
            "validation_perplexity": baseline["validation"]["perplexity"],
            "test_perplexity": baseline["test"]["perplexity"],
        },
        "longrun_best": {
            "validation_loss": final_val, "test_loss": final_test,
            "validation_perplexity": final["validation"]["perplexity"],
            "test_perplexity": final["test"]["perplexity"],
        },
        "delta": {
            "validation_loss": final_val - baseline_val,
            "test_loss": final_test - baseline_test,
        },
        "validation_improved": final_val < baseline_val,
        "test_improved": final_test < baseline_test,
        "publish_recommended": final_val < baseline_val,
        "samples": samples,
        "note": (
            "The best checkpoint is selected using validation loss. Test loss is reported "
            "once as held-out evaluation and is not used for checkpoint selection."
        ),
    }
    (REPORTS / "comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS / "generation_samples.json").write_text(
        json.dumps(samples, indent=2) + "\n", encoding="utf-8"
    )

    token = os.environ.get("HF_TOKEN")
    if not args.skip_publish and token and summary["publish_recommended"]:
        run_logged(
            "huggingface_publish",
            [
                "cogitron", "publish", "--repo", "teddyoas/Cogitron-TinyStories-1550",
                "--checkpoint", str(best_checkpoint), "--tokenizer-dir", str(TOKENIZER),
                "--dataset", "TinyStories", "--private",
                "--message", f"Publish improved Cogitron TinyStories checkpoint at step {actual_step}",
            ],
        )
        summary["published_to_huggingface"] = True
    else:
        summary["published_to_huggingface"] = False
        if not token:
            summary["publish_note"] = "HF_TOKEN unavailable; no Hugging Face update attempted."
        elif not summary["publish_recommended"]:
            summary["publish_note"] = "Validation loss did not improve; existing model repo was preserved."
        else:
            summary["publish_note"] = "Publishing explicitly skipped."

    (REPORTS / "comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== EXPERIMENT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Reports: {REPORTS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
