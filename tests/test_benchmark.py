import pytest
import torch

from cogitron.benchmark import benchmark_generation
from cogitron.model.gpt import GPTModel


def test_benchmark_reports_latency_and_throughput():
    model = GPTModel({
        "vocab_size": 11, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False,
    }).eval()
    result = benchmark_generation(model, torch.tensor([[1, 2]]), max_new_tokens=2, warmup=0, repeats=1)
    assert result["latency_seconds"] >= 0
    assert result["tokens_per_second"] > 0
    assert result["generated_tokens"] == 2
    assert result["peak_memory_bytes"] is None


def test_benchmark_rejects_invalid_repeats():
    model = GPTModel({
        "vocab_size": 11, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False,
    })
    with pytest.raises(ValueError, match="repeats"):
        benchmark_generation(model, torch.tensor([[1]]), repeats=0)


def test_benchmark_restores_model_mode():
    model = GPTModel({
        "vocab_size": 11, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False,
    }).train()
    benchmark_generation(model, torch.tensor([[1, 2]]), max_new_tokens=1, warmup=0, repeats=1)
    assert model.training is True


def test_benchmark_rejects_prompt_tokens_outside_vocabulary():
    model = GPTModel({
        "vocab_size": 11, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False,
    })
    with pytest.raises(ValueError, match="vocabulary"):
        benchmark_generation(model, torch.tensor([[11]]), max_new_tokens=1, warmup=0, repeats=1)


def test_benchmark_restores_mode_after_generation_error(monkeypatch):
    import cogitron.benchmark as benchmark_module
    model = GPTModel({
        "vocab_size": 11, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False,
    }).train()
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(benchmark_module, "generate_text", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        benchmark_generation(model, torch.tensor([[1]]), max_new_tokens=1, warmup=0, repeats=1)
    assert model.training is True
