import json

import torch

from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.train.seq2seq_pretrain import generate_seq2seq, pretrain_seq2seq


def _write_jsonl(path, texts):
    path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in texts),
        encoding="utf-8",
    )


def test_cpu_seq2seq_training_checkpoint_resume_and_generation(tmp_path):
    torch.set_num_threads(1)
    texts = [
        "Cogitron learns language from carefully prepared examples.",
        "A small encoder decoder model predicts missing spans.",
        "Training should save checkpoints and restore model state.",
        "The same validation examples are used for repeatable evaluation.",
        "This CPU smoke test verifies the complete training workflow.",
        "The model can generate tokens after the training run.",
    ]
    tokenizer = CogitronTokenizer.from_config(
        {
            "backend": "train_bpe",
            "train_vocab_size": 96,
            "min_frequency": 1,
            "special_tokens": ["<|endoftext|>"],
        },
        texts=texts,
    )
    tokenizer_dir = tmp_path / "source_tokenizer"
    tokenizer.save(tokenizer_dir)

    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    _write_jsonl(train_path, texts)
    _write_jsonl(val_path, texts[:3])

    output_dir = tmp_path / "checkpoints"
    config = {
        "model": {
            "emb_dim": 32,
            "n_heads": 4,
            "n_kv_heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "ffn_dim": 64,
            "max_source_length": 12,
            "max_target_length": 12,
            "drop_rate": 0.0,
            "use_rope": True,
            "tie_embeddings": True,
            "moe_experts": 0,
        },
        "data": {
            "tokenizer_path": str(tokenizer_dir),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "chunk_length": 12,
            "sentinel_tokens": ["<extra_id_0>", "<extra_id_1>", "<extra_id_2>"],
            "noise_density": 0.25,
            "mean_noise_span_length": 2.0,
            "num_workers": 0,
        },
        "train": {
            "output_dir": str(output_dir),
            "batch_size": 2,
            "grad_accum_steps": 1,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "max_steps": 1,
            "eval_every": 1,
            "save_every": 1,
            "log_every": 1,
            "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.0,
            "seed": 17,
            "device": "cpu",
            "dtype": "float32",
            "resume": None,
        },
    }

    first = pretrain_seq2seq(config)
    assert first["steps"] == 1
    checkpoint_path = output_dir / "latest.pt"
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 1
    assert checkpoint["tokens_seen"] > 0
    assert checkpoint["model_state"]

    # Resume from the checkpoint and advance exactly one additional step.
    config["train"]["max_steps"] = 2
    second = pretrain_seq2seq(config)
    assert second["steps"] == 2
    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert resumed["tokens_seen"] > checkpoint["tokens_seen"]

    trained_tokenizer = CogitronTokenizer.load(output_dir / "tokenizer")
    sentinel_ids = trained_tokenizer.add_special_tokens(
        ["<extra_id_0>", "<extra_id_1>", "<extra_id_2>"]
    )
    assert len(sentinel_ids) == 3
    from cogitron.model.seq2seq import CogitronSeq2Seq

    model_cfg = dict(config["model"])
    model_cfg["vocab_size"] = trained_tokenizer.vocab_size
    model = CogitronSeq2Seq.from_config(model_cfg)
    model.load_state_dict(resumed["model_state"])
    source = torch.tensor([[sentinel_ids[0], 5, 6]], dtype=torch.long)
    generated = generate_seq2seq(
        model,
        source,
        decoder_start_token_id=int(trained_tokenizer.eos_token_id),
        eos_token_id=int(trained_tokenizer.eos_token_id),
        max_new_tokens=3,
    )
    assert generated.shape[0] == 1
    assert 1 <= generated.shape[1] <= 4
