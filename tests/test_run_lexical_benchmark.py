"""Tests for the CPU lexical baseline prediction runner."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.run_lexical_benchmark import (  # noqa: E402
    generate_prediction,
    read_test_rows,
    run_benchmark,
)


class FakeTokenizer:
    eos_token_id = 0

    def __call__(self, prompt, return_tensors, add_special_tokens):
        assert return_tensors == "pt"
        assert add_special_tokens is False
        return {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])}

    def decode(self, token_ids, skip_special_tokens):
        assert skip_special_tokens is True
        return "generated answer"


class FakeModel:
    config = SimpleNamespace(context_length=12)

    def generate(self, input_ids, max_new_tokens, do_sample, use_cache,
                 eos_token_id, pad_token_id):
        assert input_ids.shape[1] <= 9
        assert max_new_tokens == 3
        assert do_sample is False
        assert use_cache is False
        assert eos_token_id == pad_token_id == 0
        return torch.cat((input_ids, torch.tensor([[42, 0, 0]])), dim=1)


def write_gold(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_read_test_rows_rejects_non_test_split_and_duplicate_ids(tmp_path):
    path = tmp_path / "gold.jsonl"
    write_gold(path, [{"example_id": "a", "split": "train", "prompt": "x"}])
    with pytest.raises(ValueError, match="not from the test split"):
        read_test_rows(path)

    write_gold(
        path,
        [
            {"example_id": "a", "split": "test", "prompt": "x"},
            {"example_id": "a", "split": "test", "prompt": "y"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate test example ID"):
        read_test_rows(path)


def test_generate_prediction_is_deterministic_cpu_and_context_bounded():
    prediction = generate_prediction("a long prompt", FakeModel(), FakeTokenizer(), 3)
    assert prediction == "generated answer"


def test_run_benchmark_writes_complete_prediction_rows(tmp_path):
    gold = tmp_path / "test.jsonl"
    output = tmp_path / "predictions.jsonl"
    write_gold(
        gold,
        [
            {"example_id": "one", "split": "test", "prompt": "define one"},
            {"example_id": "two", "split": "test", "prompt": "define two"},
        ],
    )

    result = run_benchmark(
        gold, output, FakeModel(), FakeTokenizer(), max_new_tokens=3
    )
    predictions = [json.loads(line) for line in output.read_text().splitlines()]
    assert result["device"] == "cpu"
    assert result["coverage"] == 1.0
    assert [row["example_id"] for row in predictions] == ["one", "two"]
    assert all(row["prediction"] == "generated answer" for row in predictions)
