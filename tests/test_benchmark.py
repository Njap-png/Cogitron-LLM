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
