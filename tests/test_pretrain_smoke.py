from __future__ import annotations

import json

import torch
from click.testing import CliRunner

from cogitron.cli import main
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.train.pretrain import pretrain


def _write_jsonl(path, texts):
    path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in texts),
        encoding="utf-8",
    )


def test_cpu_pretraining_smoke_and_checkpoint_resume(tmp_path):
    processed = tmp_path / "processed"
    tokenizer_dir = processed / "tokenizer"
    train_texts = [
        ("the quick brown fox jumps over the lazy dog " * 5) + str(index)
        for index in range(4)
    ]
    val_texts = [
        ("a small validation document for language modelling " * 5) + str(index)
        for index in range(2)
    ]
    tokenizer = CogitronTokenizer.from_config(
        {
            "backend": "train_bpe",
            "train_vocab_size": 64,
            "min_frequency": 1,
            "special_tokens": ["<|endoftext|>"],
        },
        texts=train_texts + val_texts,
    )
    tokenizer.save(tokenizer_dir)

    train_path = processed / "train.jsonl"
    val_path = processed / "val.jsonl"
    _write_jsonl(train_path, train_texts)
    _write_jsonl(val_path, val_texts)

    output_dir = tmp_path / "checkpoints"
    cfg = {
        "model": {
            "vocab_size": tokenizer.vocab_size,
            "context_length": 8,
            "emb_dim": 16,
            "n_heads": 2,
            "n_layers": 1,
            "drop_rate": 0.0,
            "qkv_bias": False,
        },
        "tokenizer": {"backend": "train_bpe"},
        "data": {
            "processed_dir": str(processed),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "text_column": "text",
            "num_workers": 0,
            "pin_memory": False,
        },
        "train": {
            "output_dir": str(output_dir),
            "batch_size": 1,
            "grad_accum_steps": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "betas": [0.9, 0.95],
            "max_steps": 2,
            "warmup_steps": 0,
            "lr_schedule": "constant",
            "min_lr_ratio": 0.1,
            "eval_every": 1,
            "save_every": 1,
            "keep_last_checkpoints": 2,
            "log_every": 1,
            "max_grad_norm": 1.0,
            "seed": 123,
            "device": "cpu",
            "dtype": "float32",
            "resume": None,
        },
    }

    first = pretrain(cfg)
    assert first["steps"] == 2
    latest = output_dir / "latest.pt"
    checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 2
    assert checkpoint["optimizer_state"]
    assert {"python", "numpy", "torch"} <= checkpoint["rng_state"].keys()

    cfg["train"]["max_steps"] = 3
    resumed = pretrain(cfg)
    assert resumed["steps"] == 3
    final_checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
    assert final_checkpoint["step"] == 3
    assert final_checkpoint["model_state"]


    evaluated = CliRunner().invoke(
        main,
        [
            "evaluate",
            "--checkpoint",
            str(latest),
            "--dataset",
            str(val_path),
            "--tokenizer-dir",
            str(tokenizer_dir),
            "--batch-size",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    evaluation_report = json.loads(evaluated.output)
    assert evaluation_report["validation"]["tokens"] > 0
    assert evaluation_report["validation"]["perplexity"] > 0


    generated = CliRunner().invoke(
        main,
        [
            "generate",
            "--checkpoint",
            str(latest),
            "--prompt",
            "the quick",
            "--tokenizer-dir",
            str(tokenizer_dir),
            "--max-new-tokens",
            "1",
            "--top-k",
            "0",
            "--temperature",
            "0",
            "--device",
            "cpu",
        ],
    )
    assert generated.exit_code == 0, generated.output
    assert generated.output.strip()
