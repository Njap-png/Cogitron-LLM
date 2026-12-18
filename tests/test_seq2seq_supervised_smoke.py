import json

import torch

from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.train.seq2seq_supervised import train_supervised


def _write_pairs(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_supervised_prompt_response_training_smoke(tmp_path):
    torch.set_num_threads(1)
    rows = [
        {"prompt": "What is Cogitron?", "response": "Cogitron is a language model.", "training_eligible": True},
        {"prompt": "What learns language?", "response": "A model learns language.", "training_eligible": True},
        {"prompt": "Explain training.", "response": "Training updates model weights.", "training_eligible": True},
        {"prompt": "What is a decoder?", "response": "A decoder generates tokens.", "training_eligible": True},
    ]
    tokenizer = CogitronTokenizer.from_config(
        {"backend": "train_bpe", "train_vocab_size": 128, "min_frequency": 1,
         "special_tokens": ["<|endoftext|>"]},
        texts=[row[key] for row in rows for key in ("prompt", "response")],
    )
    tokenizer.ensure_pad_token()
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save(tokenizer_dir)
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write_pairs(train_path, rows)
    _write_pairs(val_path, rows[:2])
    output = tmp_path / "output"
    cfg = {
        "model": {"emb_dim": 32, "n_heads": 4, "n_kv_heads": 4,
            "encoder_layers": 1, "decoder_layers": 1, "ffn_dim": 64,
            "max_source_length": 24, "max_target_length": 24, "drop_rate": 0.0,
            "use_rope": True, "tie_embeddings": True, "scale_tied_embeddings": True,
            "moe_experts": 0},
        "data": {"tokenizer_path": str(tokenizer_dir), "train_path": str(train_path),
            "val_path": str(val_path), "pad_token": "<|pad|>"},
        "train": {"output_dir": str(output), "batch_size": 2, "eval_batch_size": 2,
            "grad_accum_steps": 1, "learning_rate": 1e-3, "weight_decay": 0.0,
            "max_steps": 2, "eval_every": 1, "save_every": 1, "log_every": 1,
            "max_grad_norm": 1.0, "moe_aux_loss_coef": 0.0, "seed": 19,
            "device": "cpu", "dtype": "float32"},
    }
    result = train_supervised(cfg, log=lambda _: None)
    assert result["steps"] == 2
    assert result["train_examples"] == 4
    assert result["validation_examples"] == 2
    checkpoint = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 2
    assert checkpoint["tokens_seen"] > 0
    assert checkpoint["pad_token_id"] != checkpoint["eos_token_id"]
    assert checkpoint["model_state"]
    assert (output / "heldout_evaluation.json").exists() is False
