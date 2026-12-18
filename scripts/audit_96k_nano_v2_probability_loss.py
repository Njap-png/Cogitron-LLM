"""CPU-only apples-to-apples probability/loss audit for Cogitron 96K Nano V2.

Reuses the exact 8k/1k reservoir samples, tokenizer, dataset preprocessing,
collator, checkpoint, and validation labels used by the V2 diagnosis. Evaluates
the model and global/position unigram baselines on identical non-masked target
positions. No training, GPU, Modal, Drive, or held-out test access.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cogitron.data.seq2seq_pairs import PromptResponseCollator, PromptResponseDataset, task_family
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT_PATH = "experiments/96k-nano-generalization-v2/model_weights.pt"
TRAIN_N, VAL_N = 8000, 1000
TRAIN_SEED, VAL_SEED = 20261221, 20261222
ALPHA = 0.1
BATCH_SIZE = 4
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-learning-diagnosis/probability_loss_audit.json"
CALIBRATION_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001)


def reservoir_jsonl(path: str, n: int, seed: int):
    rng, chosen, seen = random.Random(seed), [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not row.get("training_eligible", False) or not prompt or not response:
                continue
            seen += 1
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(chosen) < n:
                chosen.append(item)
            else:
                j = rng.randrange(seen)
                if j < n:
                    chosen[j] = item
    if len(chosen) != n:
        raise RuntimeError(f"Expected {n} eligible rows from {path}; found {len(chosen)}")
    return chosen, seen


def build_baseline(train_set, vocab_size: int, pad_id: int):
    global_counts = Counter()
    positions = defaultdict(Counter)
    for source, target, _family in train_set.rows:
        for pos, token in enumerate(target):
            if token == pad_id:
                raise RuntimeError("PAD found in an unmasked training target")
            global_counts[token] += 1
            positions[pos][token] += 1
    support = vocab_size - 1  # model explicitly masks PAD from its output distribution
    if pad_id in global_counts:
        raise RuntimeError("PAD must not occur in baseline target counts")
    global_total = sum(global_counts.values())
    global_den = global_total + ALPHA * support
    return global_counts, positions, global_den, support


def make_baseline_profile(counts: Counter, denominator: float, support: int):
    entropy = 0.0
    for count in counts.values():
        q = (count + ALPHA) / denominator
        entropy -= q * math.log(max(q, 1e-300))
    unseen = support - len(counts)
    if unseen > 0:
        q = ALPHA / denominator
        entropy -= unseen * q * math.log(max(q, 1e-300))
    maximum = max(counts.values()) if counts else 0
    prediction = min((token for token, count in counts.items() if count == maximum), default=0)
    confidence = (maximum + ALPHA) / denominator
    return {"counts": counts, "denominator": denominator, "entropy": entropy,
            "prediction": prediction, "confidence": confidence}


def baseline_stats(profile, target: int):
    counts = profile["counts"]
    p = (counts.get(target, 0) + ALPHA) / profile["denominator"]
    return (-math.log(max(p, 1e-300)), p, profile["entropy"],
            int(target == profile["prediction"]), profile["confidence"])


def new_accumulator():
    return {"n": 0, "nll": 0.0, "correct": 0, "correct_prob": 0.0,
            "entropy": 0.0, "confidence": 0.0, "calibration": [
                {"lower": CALIBRATION_EDGES[i], "upper": CALIBRATION_EDGES[i+1],
                 "count": 0, "confidence_sum": 0.0, "correct": 0}
                for i in range(len(CALIBRATION_EDGES)-1)]}


def add_model_batch(acc, logits, labels, valid):
    # Only valid labels enter any metric. PAD is already excluded by model.decode().
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    safe_labels = labels.masked_fill(~valid, 0)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_prob = token_logp.exp()
    confidence, predictions = probs.max(dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    correct = predictions.eq(labels) & valid
    for mask in (valid,):
        n = int(mask.sum())
        acc["n"] += n
        acc["nll"] += float((-token_logp[mask]).sum())
        acc["correct"] += int(correct[mask].sum())
        acc["correct_prob"] += float(token_prob[mask].sum())
        acc["entropy"] += float(entropy[mask].sum())
        acc["confidence"] += float(confidence[mask].sum())
        conf_cpu = confidence[mask].detach().cpu().tolist()
        corr_cpu = correct[mask].detach().cpu().tolist()
        for c, hit in zip(conf_cpu, corr_cpu):
            for b in acc["calibration"]:
                if b["lower"] <= c < b["upper"]:
                    b["count"] += 1
                    b["confidence_sum"] += c
                    b["correct"] += int(hit)
                    break
    return ((-token_logp).detach().cpu(), correct.detach().cpu(),
            token_prob.detach().cpu(), entropy.detach().cpu(), confidence.detach().cpu())


def add_model_scalar(acc, nll, hit, correct_prob, entropy, confidence):
    acc["n"] += 1
    acc["nll"] += float(nll)
    acc["correct"] += int(hit)
    acc["correct_prob"] += float(correct_prob)
    acc["entropy"] += float(entropy)
    acc["confidence"] += float(confidence)
    for b in acc["calibration"]:
        if b["lower"] <= confidence < b["upper"]:
            b["count"] += 1
            b["confidence_sum"] += float(confidence)
            b["correct"] += int(hit)
            break


def finalize_model(acc):
    n = max(acc["n"], 1)
    bins = []
    ece = 0.0
    for b in acc["calibration"]:
        count = b["count"]
        item = {**b,
                "mean_confidence": b["confidence_sum"] / count if count else None,
                "accuracy": b["correct"] / count if count else None}
        if count:
            ece += count / n * abs(item["mean_confidence"] - item["accuracy"])
        bins.append(item)
    return {"tokens": acc["n"], "mean_nll": acc["nll"]/n,
            "token_accuracy": acc["correct"]/n,
            "mean_probability_of_correct_token": acc["correct_prob"]/n,
            "mean_predictive_entropy_nats": acc["entropy"]/n,
            "mean_top1_confidence": acc["confidence"]/n,
            "expected_calibration_error_10_bins": ece,
            "calibration_bins": bins}


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    if torch.cuda.is_available():
        # Explicitly remain CPU-only even if Colab has a GPU attached.
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    tokenizer_root = Path(snapshot_download(repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token))
    tokenizer = CogitronTokenizer.load(tokenizer_root / TOKENIZER_PATH)
    eos_id, pad_id = int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001 or eos_id != 0 or pad_id != 96000:
        raise RuntimeError("Tokenizer contract mismatch: expected vocab=96001, EOS=0, PAD=96000")

    checkpoint_path = hf_hub_download(repo_id=MODEL_REPO, repo_type="model",
        filename=CHECKPOINT_PATH, token=token)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_pad_id = int(checkpoint.get("pad_token_id", -1))
    if checkpoint_pad_id != pad_id:
        raise RuntimeError(
            f"Checkpoint PAD ID {checkpoint_pad_id} does not match tokenizer PAD ID {pad_id}"
        )
    # The training artifact stores PAD separately from model_cfg. Restore it
    # before construction so decode() masks the PAD output logit consistently.
    model_cfg = dict(checkpoint["model_cfg"])
    model_cfg["pad_token_id"] = pad_id
    model = CogitronSeq2Seq(model_cfg).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])
    model_vocab = int(model_cfg["vocab_size"])
    if model_vocab != tokenizer.vocab_size:
        raise RuntimeError(f"Model vocab {model_vocab} != tokenizer vocab {tokenizer.vocab_size}")

    train_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl", revision=DATASET_REVISION, token=token)
    val_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl", revision=DATASET_REVISION, token=token)
    train_rows, train_seen = reservoir_jsonl(train_file, TRAIN_N, TRAIN_SEED)
    val_rows, val_seen = reservoir_jsonl(val_file, VAL_N, VAL_SEED)

    with tempfile.TemporaryDirectory(prefix="cogitron-v2-probability-audit-") as tmp:
        train_path, val_path = Path(tmp)/"train.jsonl", Path(tmp)/"validation.jsonl"
        train_path.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in train_rows), encoding="utf-8")
        val_path.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in val_rows), encoding="utf-8")
        train_set = PromptResponseDataset(str(train_path), tokenizer,
            max_source_length=model.max_source_length, max_target_length=model.max_target_length)
        val_set = PromptResponseDataset(str(val_path), tokenizer,
            max_source_length=model.max_source_length, max_target_length=model.max_target_length)
        collator = PromptResponseCollator(pad_token_id=pad_id,
            decoder_start_token_id=int(checkpoint["decoder_start_token_id"]))
        val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator)

        global_counts, pos_counts, global_den, support = build_baseline(train_set, tokenizer.vocab_size, pad_id)
        global_profile = make_baseline_profile(global_counts, global_den, support)
        position_profiles = {pos: make_baseline_profile(counts, sum(counts.values()) + ALPHA * support, support) for pos, counts in pos_counts.items()}
        model_acc, global_acc, position_acc = new_accumulator(), new_accumulator(), new_accumulator()
        family_model = defaultdict(new_accumulator)
        family_global = defaultdict(new_accumulator)
        family_position = defaultdict(new_accumulator)
        pos_model = defaultdict(new_accumulator)
        pos_global = defaultdict(new_accumulator)
        pos_position = defaultdict(new_accumulator)
        target_count = pad_count = eos_count = ignored_positions = 0
        valid_positions = 0

        model.eval()
        with torch.inference_mode():
            for batch in tqdm(val_loader, desc="CPU probability audit", unit="batch"):
                labels = batch["labels"].to(device)
                valid = labels.ne(-100)
                if bool((labels[valid] == pad_id).any()):
                    raise RuntimeError("PAD appeared in valid validation labels")
                pad_count += int((labels == pad_id).sum())
                target_count += int(valid.sum())
                ignored_positions += int(valid.numel() - valid.sum())
                eos_count += int(((labels == eos_id) & valid).sum())

                output = model(batch["input_ids"].to(device), batch["decoder_input_ids"].to(device),
                    batch["attention_mask"].to(device), batch["decoder_attention_mask"].to(device))
                logits = output["logits"].float()
                # Structural checks: PAD excluded; ignored positions are never scored.
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("Non-finite model logits detected")
                if not bool((logits[..., pad_id] < -1e20).all()):
                    raise RuntimeError("Model PAD logit is not masked")

                model_values = add_model_batch(model_acc, logits, labels, valid)
                model_nll, model_correct, model_correct_prob, model_entropy, model_confidence = model_values
                families = batch["task_family"]
                for i, family in enumerate(families):
                    row_valid = valid[i]
                    for pos in torch.nonzero(row_valid, as_tuple=False).flatten().tolist():
                        add_model_scalar(family_model[family], model_nll[i, pos], model_correct[i, pos],
                            model_correct_prob[i, pos], model_entropy[i, pos], model_confidence[i, pos])
                        add_model_scalar(pos_model[pos], model_nll[i, pos], model_correct[i, pos],
                            model_correct_prob[i, pos], model_entropy[i, pos], model_confidence[i, pos])
                        target = int(labels[i, pos])
                        g = baseline_stats(global_profile, target)
                        p = baseline_stats(position_profiles.get(pos, global_profile), target)
                        # Accumulate scalar baseline scores using same token positions.
                        for acc, values in ((global_acc, g), (position_acc, p),
                                            (family_global[family], g), (family_position[family], p),
                                            (pos_global[pos], g), (pos_position[pos], p)):
                            acc["n"] += 1
                            acc["nll"] += values[0]
                            acc["correct_prob"] += values[1]
                            acc["entropy"] += values[2]
                            acc["correct"] += values[3]
                            acc["confidence"] += values[4]
                        valid_positions += 1

        # Global model metrics are kept separate from baseline accumulators.
        # Re-run compact aggregation names to avoid mixing baseline sums into model values.
        # The model accumulator above contains only model scores; baseline accumulators are
        # explicitly reported with identical target positions.
        def finish_baseline(acc):
            n = max(acc["n"], 1)
            return {"tokens": acc["n"], "mean_nll": acc["nll"]/n,
                "token_accuracy": acc["correct"]/n,
                "mean_probability_of_correct_token": acc["correct_prob"]/n,
                "mean_predictive_entropy_nats": acc["entropy"]/n,
                "mean_top1_confidence": acc["confidence"]/n}

        report = {
            "experiment": "Cogitron 96K Nano V2 CPU probability/loss audit",
            "checkpoint": f"{MODEL_REPO}/{CHECKPOINT_PATH}",
            "github_source_commit": os.environ.get("COGITRON_AUDIT_COMMIT", "set-by-colab-run-cell"),
            "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
            "train_sample_size": len(train_rows), "train_eligible_rows_scanned": train_seen,
            "train_sampling_seed": TRAIN_SEED, "validation_sample_size": len(val_rows),
            "validation_eligible_rows_scanned": val_seen, "validation_sampling_seed": VAL_SEED,
            "device": "CPU", "gpu_compute_used": False, "training_performed": False,
            "test_split_accessed": False, "tokenizer_vocab_size": tokenizer.vocab_size,
            "eos_token_id": eos_id, "pad_token_id": pad_id,
            "decoder_start_token_id": int(checkpoint["decoder_start_token_id"]),
            "target_mask_audit": {"valid_target_tokens": target_count,
                "ignored_label_positions": ignored_positions,
                "valid_PAD_targets": pad_count, "valid_EOS_targets": eos_count,
                "PAD_targets_absent": pad_count == 0, "EOS_included_as_target": True},
            "evaluation_contract": {
                "all_methods_scored_same_validation_targets": True,
                "ignored_label_value": -100, "loss": "unsmoothed token mean NLL",
                "baseline_smoothing_alpha": ALPHA,
                "baseline_support_size": support,
                "PAD_excluded_from_model_and_baseline_support": True,
                "EOS_included": True,
                "position_baseline_fallback": "global unigram counts when position absent in train",
            },
            "model": finalize_model(model_acc),
            "global_unigram": finish_baseline(global_acc),
            "position_unigram": finish_baseline(position_acc),
            "by_task_family": {
                fam: {"model": finalize_model(family_model[fam]),
                      "global_unigram": finish_baseline(family_global[fam]),
                      "position_unigram": finish_baseline(family_position[fam])}
                for fam in sorted(set(family_model) | set(family_global))
            },
            "by_response_position_first_12": {
                str(pos): {"model": finalize_model(pos_model[pos]) if pos_model[pos]["n"] else None,
                    "global_unigram": finish_baseline(pos_global[pos]),
                    "position_unigram": finish_baseline(pos_position[pos])}
                for pos in range(12) if pos_global[pos]["n"]
            },
            "notes": [
                "Model and both baselines are scored on exactly the same validation labels and mask.",
                "Baseline distributions use additive alpha smoothing over the non-PAD vocabulary.",
                "Model loss is unsmoothed NLL from the actual masked model softmax; do not compare it directly to the earlier smoothed baseline losses.",
                "Entropy and calibration are computed for model probabilities; baseline entropy is computed analytically.",
                "This is evaluation only; it does not update weights or inspect the test split."
            ],
        }

    local = Path("/tmp/cogitron_v2_probability_loss_audit.json")
    local.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    HfApi(token=token).upload_file(path_or_fileobj=str(local), path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Upload CPU-only V2 apples-to-apples probability loss audit")
    print("PROBABILITY_LOSS_AUDIT_COMPLETE " + json.dumps({
        "model_nll": report["model"]["mean_nll"],
        "global_unigram_nll": report["global_unigram"]["mean_nll"],
        "position_unigram_nll": report["position_unigram"]["mean_nll"],
        "model_accuracy": report["model"]["token_accuracy"],
        "global_accuracy": report["global_unigram"]["token_accuracy"],
        "position_accuracy": report["position_unigram"]["token_accuracy"],
        "tokens": target_count, "uploaded": REPORT_PATH
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
