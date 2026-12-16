"""Finalize a live Colab T4 run and write reproducible evidence under reports/colab-t4.

Run from the repository root while the Colab runtime still has the checkpoint and data.
The script evaluates the 300-step checkpoint, verifies +50-step resume, extends training
by 1,200 additional steps, then evaluates and generates from the final checkpoint.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "colab-t4"
CHECKPOINT = ROOT / "checkpoints" / "tinystories_t4" / "latest.pt"
TOKENIZER = ROOT / "data" / "tinystories" / "tokenizer"
TRAIN = ROOT / "data" / "tinystories" / "train"
VAL = ROOT / "data" / "tinystories" / "val"
TEST = ROOT / "data" / "tinystories" / "test"
CONFIG = ROOT / "configs" / "colab-t4.yaml"


def run_logged(name: str, args: list[str], *, json_output: bool = False) -> str:
    completed = subprocess.run(
        args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    output = completed.stdout
    (REPORTS / f"{name}.log").write_text(output, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"{name} failed with exit code {completed.returncode}. "
            f"See {REPORTS / (name + '.log')}\n{output[-6000:]}"
        )
    if json_output:
        start = output.find("{")
        if start < 0:
            raise RuntimeError(f"{name} did not emit JSON output")
        parsed = json.loads(output[start:])
        (REPORTS / f"{name}.json").write_text(
            json.dumps(parsed, indent=2) + "\n", encoding="utf-8"
        )
    return output


def evaluate(label: str) -> None:
    run_logged(
        label,
        [
            "cogitron", "evaluate", "--checkpoint", str(CHECKPOINT),
            "--dataset", str(VAL), "--train-dataset", str(TRAIN),
            "--test-dataset", str(TEST), "--tokenizer-dir", str(TOKENIZER),
            "--batch-size", "4", "--device", "cuda",
        ],
        json_output=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extended-steps", type=int, default=1200,
        help="Additional steps after the +50 resume check; use 0 to skip.",
    )
    args = parser.parse_args()
    if args.extended_steps < 0:
        parser.error("--extended-steps cannot be negative")
    REPORTS.mkdir(parents=True, exist_ok=True)
    for required in (CHECKPOINT, TOKENIZER / "cogitron_tokenizer.json", TRAIN, VAL, TEST, CONFIG):
        if not required.exists():
            raise FileNotFoundError(
                f"Required Colab artifact missing: {required}. "
                "Run this in the original Colab runtime before it is reset."
            )

    evaluate("evaluation_before_resume")
    run_logged(
        "resume_50",
        ["cogitron", "train", "--config", str(CONFIG), "--device", "cuda",
         "--batch-size", "4", "--new-steps", "50"],
    )
    evaluate("evaluation_after_resume")

    if args.extended_steps:
        run_logged(
            "extended_training",
            ["cogitron", "train", "--config", str(CONFIG), "--device", "cuda",
             "--batch-size", "4", "--new-steps", str(args.extended_steps)],
        )
        evaluate("evaluation_final")

    generation = run_logged(
        "generation",
        ["cogitron", "generate", "--checkpoint", str(CHECKPOINT),
         "--tokenizer-dir", str(TOKENIZER),
         "--prompt", "Once upon a time, in a small village",
         "--max-new-tokens", "100", "--temperature", "0.8", "--device", "cuda"],
    )
    (REPORTS / "generation.txt").write_text(generation, encoding="utf-8")

    sidecar = CHECKPOINT.with_suffix(".json")
    if sidecar.exists():
        (REPORTS / "checkpoint_summary.json").write_text(
            sidecar.read_text(encoding="utf-8"), encoding="utf-8"
        )
    metrics = ROOT / "checkpoints" / "tinystories_t4" / "metrics.jsonl"
    if metrics.exists():
        (REPORTS / "metrics.jsonl").write_text(
            metrics.read_text(encoding="utf-8"), encoding="utf-8"
        )
    print(f"All follow-up evidence saved to {REPORTS}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
