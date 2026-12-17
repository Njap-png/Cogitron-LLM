"""Run the pinned quality-v3 lexical baseline on a Modal T4 GPU.

The function has a 20-minute execution cap and checkpoints predictions to a
separate Hugging Face dataset folder every 500 examples. Re-run the same
command to resume from the latest checkpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

DATASET_ID = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
MODEL_ID = "teddyoas/Cogitron-TinyStories-1550"
MODEL_REVISION = "6d634da39261746426d1940a771084fb7c524082"
GOLD_FILE = "versions/quality-v3/lexical_examples_cc_by_4.0/test.jsonl"
RESULT_PREFIX = "benchmark-results/quality-v3-modal-t4-20261217"
BATCH_SIZE = 500
MAX_NEW_TOKENS = 32
RUN_BUDGET_SECONDS = 17 * 60

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Set HF_TOKEN in the local environment before running Modal.")

app = modal.App("cogitron-quality-v3-t4-benchmark")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "huggingface_hub", "requests", "tqdm")
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") != "test":
                raise ValueError(f"Invalid test row at line {line_no}")
            example_id = row.get("example_id")
            prompt = row.get("prompt")
            if not isinstance(example_id, str) or not example_id:
                raise ValueError(f"Invalid example_id at line {line_no}")
            if example_id in seen:
                raise ValueError(f"Duplicate example_id: {example_id}")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Invalid prompt at line {line_no}")
            seen.add(example_id)
            rows.append(row)
    return rows


def _upload_text(api: Any, text: str, path_in_repo: str, message: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".jsonl") as tmp:
        tmp.write(text)
        tmp.flush()
        api.upload_file(
            path_or_fileobj=tmp.name,
            path_in_repo=path_in_repo,
            repo_id=DATASET_ID,
            repo_type="dataset",
            commit_message=message,
        )


@app.function(
    image=image,
    gpu="T4",
    timeout=20 * 60,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": HF_TOKEN})],
)
def run_benchmark() -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm.auto import tqdm

    started = time.monotonic()
    print("[benchmark] Starting Modal T4 run; loading pinned test split.", flush=True)
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    gold_path = Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            filename=GOLD_FILE,
            revision=DATASET_REVISION,
            token=token,
        )
    )
    rows = _read_jsonl(gold_path)
    expected_ids = {row["example_id"] for row in rows}

    checkpoint_path = f"{RESULT_PREFIX}/predictions.jsonl"
    repo_files = set(api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset"))
    predictions: dict[str, str] = {}
    if checkpoint_path in repo_files:
        prior_path = hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            filename=checkpoint_path,
            token=token,
        )
        with open(prior_path, encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                item = json.loads(line)
                example_id = item.get("example_id")
                prediction = item.get("prediction")
                if example_id not in expected_ids or not isinstance(prediction, str):
                    raise ValueError(f"Invalid checkpoint row {line_no}")
                if example_id in predictions:
                    raise ValueError(f"Duplicate checkpoint ID: {example_id}")
                predictions[example_id] = prediction

    print(
        f"[benchmark] Resuming with {len(predictions):,}/{len(rows):,} predictions already checkpointed.",
        flush=True,
    )
    print("[benchmark] Loading pinned model onto T4 GPU.", flush=True)
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True, token=token
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        token=token,
    )
    model.to(device)
    model.eval()
    context_length = getattr(
        model.config,
        "context_length",
        getattr(model.config, "max_position_embeddings", None),
    )
    if not isinstance(context_length, int) or context_length <= MAX_NEW_TOKENS:
        raise ValueError("Model context length is incompatible with generation.")

    newly_completed = 0
    progress = tqdm(
        total=len(rows),
        initial=len(predictions),
        desc="Quality-v3 inference",
        unit="examples",
        dynamic_ncols=True,
    )
    for row in rows:
        example_id = row["example_id"]
        if example_id in predictions:
            continue
        if time.monotonic() - started >= RUN_BUDGET_SECONDS:
            break

        prompt_budget = context_length - MAX_NEW_TOKENS
        encoded = tokenizer(
            row["prompt"], return_tensors="pt", add_special_tokens=False
        )
        input_ids = encoded["input_ids"][:, -prompt_budget:].to(device)
        if input_ids.shape[1] == 0:
            raise ValueError(f"Empty tokenized prompt for {example_id}")

        generation_args: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "use_cache": False,
        }
        if tokenizer.eos_token_id is not None:
            generation_args["eos_token_id"] = tokenizer.eos_token_id
            generation_args["pad_token_id"] = tokenizer.eos_token_id

        with torch.inference_mode():
            output_ids = model.generate(**generation_args)
        generated = output_ids[0, input_ids.shape[1]:]
        predictions[example_id] = tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()
        newly_completed += 1
        progress.update(1)
        progress.set_postfix(
            new=newly_completed,
            elapsed_min=round((time.monotonic() - started) / 60, 1),
        )

        if newly_completed % BATCH_SIZE == 0:
            progress.set_postfix(new=newly_completed, checkpoint="uploading")
            tqdm.write(
                f"[benchmark] Checkpointing {len(predictions):,}/{len(rows):,} predictions to Hugging Face."
            )
            checkpoint_text = "".join(
                json.dumps(
                    {"example_id": item["example_id"], "prediction": predictions[item["example_id"]]},
                    ensure_ascii=False,
                    sort_keys=True,
                ) + "\n"
                for item in rows
                if item["example_id"] in predictions
            )
            _upload_text(
                api,
                checkpoint_text,
                checkpoint_path,
                f"Checkpoint quality-v3 Modal T4 benchmark ({len(predictions)} predictions)",
            )
            progress.set_postfix(new=newly_completed, checkpoint="saved")
            tqdm.write(
                f"[benchmark] Checkpoint saved: {len(predictions):,}/{len(rows):,} predictions."
            )

    progress.close()
    complete = len(predictions) == len(rows)
    checkpoint_text = "".join(
        json.dumps(
            {"example_id": item["example_id"], "prediction": predictions[item["example_id"]]},
            ensure_ascii=False,
            sort_keys=True,
        ) + "\n"
        for item in rows
        if item["example_id"] in predictions
    )
    _upload_text(
        api,
        checkpoint_text,
        checkpoint_path,
        f"Save quality-v3 Modal T4 benchmark checkpoint ({len(predictions)} predictions)",
    )

    result: dict[str, Any] = {
        "status": "complete" if complete else "partial",
        "device": device,
        "gpu": "T4",
        "dataset_revision": DATASET_REVISION,
        "model_revision": MODEL_REVISION,
        "gold_examples": len(rows),
        "predictions": len(predictions),
        "coverage": len(predictions) / len(rows),
        "new_predictions_this_run": newly_completed,
        "checkpoint": checkpoint_path,
        "result_prefix": RESULT_PREFIX,
    }

    if complete:
        import requests

        evaluator_url = (
            "https://raw.githubusercontent.com/Njap-png/Cogitron-LLM/"
            "0f94f1ad3c6f049dcfea6f0826ac0a7096ff8a80/"
            "scripts/evaluate_lexical_predictions.py"
        )
        response = requests.get(evaluator_url, timeout=30)
        response.raise_for_status()
        evaluator_path = Path("/tmp/evaluate_lexical_predictions.py")
        evaluator_path.write_text(response.text, encoding="utf-8")
        predictions_path = Path("/tmp/quality-v3-predictions.jsonl")
        predictions_path.write_text(checkpoint_text, encoding="utf-8")
        metrics_path = Path("/tmp/quality-v3-metrics.json")
        subprocess.run(
            [
                "python",
                str(evaluator_path),
                "--gold",
                str(gold_path),
                "--predictions",
                str(predictions_path),
                "--output",
                str(metrics_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        metrics_text = metrics_path.read_text(encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo=f"{RESULT_PREFIX}/metrics.json",
            repo_id=DATASET_ID,
            repo_type="dataset",
            commit_message="Publish complete quality-v3 Modal T4 benchmark metrics",
        )
        result["metrics"] = json.loads(metrics_text)

    api.upload_file(
        path_or_fileobj=_write_metadata(result),
        path_in_repo=f"{RESULT_PREFIX}/run_metadata.json",
        repo_id=DATASET_ID,
        repo_type="dataset",
        commit_message="Update quality-v3 Modal T4 benchmark run metadata",
    )
    return result


def _write_metadata(result: dict[str, Any]) -> str:
    path = "/tmp/quality-v3-modal-run-metadata.json"
    Path(path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


@app.local_entrypoint()
def main() -> None:
    result = run_benchmark.remote()
    print(json.dumps(result, indent=2))
    if result["status"] == "partial":
        print(
            "Run stopped at the 17-minute work budget. Re-run the same command "
            "to resume from the Hugging Face checkpoint."
        )
