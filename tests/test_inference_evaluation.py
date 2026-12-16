from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from cogitron.evaluation import (
    compare_evaluation_results,
    evaluate_perplexity,
    summarize_generalization,
)
from cogitron.model.gpt import GPTModel, generate_text, generate_text_batch


class FixedLogitsModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.fixed_logits.view(1, 1, -1).expand(token_ids.size(0), token_ids.size(1), -1)


def tiny_model() -> GPTModel:
    return GPTModel({
        "vocab_size": 17, "context_length": 12, "emb_dim": 8,
        "n_heads": 2, "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False,
    })


def test_cached_forward_matches_full_forward():
    model = tiny_model().eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    full = model(tokens)
    first, cache = model.forward_with_cache(tokens[:, :3])
    last, _ = model.forward_with_cache(tokens[:, 3:], cache)
    torch.testing.assert_close(torch.cat((first, last), dim=1), full, atol=1e-5, rtol=1e-5)


def test_cached_generation_matches_uncached_fallback():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    cached = generate_text(model, prompt.clone(), 4, 12, top_k=None, temperature=0)
    class NoCacheModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, tokens):
            return self.inner(tokens)
    uncached = generate_text(NoCacheModel(model), prompt.clone(), 4, 12, top_k=None, temperature=0)
    assert torch.equal(cached, uncached)


def test_batch_generation_matches_individual_generation():
    model = tiny_model().eval()
    prompts = torch.tensor([[1, 2], [3, 4]])
    batch = generate_text_batch(model, prompts, 3, 12, top_k=None, temperature=0)
    individual = torch.cat([
        generate_text(model, prompts[i:i + 1], 3, 12, top_k=None, temperature=0)
        for i in range(2)
    ])
    assert torch.equal(batch, individual)


def test_perplexity_ignores_masked_targets_and_counts_tokens():
    model = FixedLogitsModel([2.0, 0.0])
    result = evaluate_perplexity(model, [
        {"input_ids": torch.tensor([[0, 1]]), "labels": torch.tensor([[0, -100]])}
    ])
    expected = torch.nn.functional.cross_entropy(torch.tensor([[2.0, 0.0]]), torch.tensor([0])).item()
    assert result["tokens"] == 1
    assert result["loss"] == pytest.approx(expected)
    assert result["perplexity"] == pytest.approx(math.exp(expected))


def test_perplexity_rejects_empty_targets():
    model = FixedLogitsModel([1.0, 0.0])
    with pytest.raises(ValueError, match="no valid target tokens"):
        evaluate_perplexity(model, [
            {"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[-100]])}
        ])


def test_compare_evaluation_results_reports_deltas_against_baseline():
    compared = compare_evaluation_results({
        "baseline.pt": {"loss": 2.0, "perplexity": 7.4, "tokens": 100},
        "new.pt": {"loss": 1.5, "perplexity": 4.5, "tokens": 100},
    }, baseline="baseline.pt")
    assert compared["baseline.pt"]["loss_delta"] == 0
    assert compared["new.pt"]["loss_delta"] == pytest.approx(-0.5)
    assert compared["new.pt"]["improved"] is True


def test_compare_evaluation_results_rejects_missing_baseline():
    with pytest.raises(ValueError, match="Unknown baseline"):
        compare_evaluation_results({"a": {"loss": 1, "perplexity": 2}}, baseline="missing")


def test_evaluation_restores_training_mode_and_reports_accuracy():
    model = FixedLogitsModel([2.0, 0.0])
    model.train()
    result = evaluate_perplexity(model, [
        {"input_ids": torch.tensor([[0, 1]]), "labels": torch.tensor([[0, 1]])}
    ])
    assert model.training is True
    assert result["accuracy"] == 0.5
    assert result["correct_tokens"] == 1


def test_evaluation_rejects_mismatched_batch_shapes():
    model = FixedLogitsModel([1.0, 0.0])
    with pytest.raises(ValueError, match="same 2D shape"):
        evaluate_perplexity(model, [
            {"input_ids": torch.tensor([[0, 1]]), "labels": torch.tensor([[0]])}
        ])


def test_evaluation_restores_mode_when_batch_validation_fails():
    model = FixedLogitsModel([1.0, 0.0])
    model.train()
    with pytest.raises(ValueError, match="same 2D shape"):
        evaluate_perplexity(model, [
            {"input_ids": torch.tensor([[0, 1]]), "labels": torch.tensor([[0]])}
        ])
    assert model.training is True

 
def test_evaluation_reports_top5_accuracy():
    model = FixedLogitsModel([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    result = evaluate_perplexity(model, [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[4]])}])
    assert result["accuracy"] == 0.0
    assert result["top5_accuracy"] == 1.0
    assert result["top5_correct_tokens"] == 1


def test_generalization_summary_flags_held_out_loss_gap():
    report = summarize_generalization({"loss": 1.0}, {"loss": 1.8}, {"loss": 1.7}, max_loss_gap=0.5)
    assert report["status"] == "warn"
    assert report["loss_gaps_vs_train"]["validation"] == pytest.approx(0.8)
    assert report["loss_gaps_vs_train"]["test"] == pytest.approx(0.7)
    assert "validation_generalization_gap" in report["warnings"]


def test_generalization_summary_validates_threshold_and_losses():
    with pytest.raises(ValueError, match="non-negative"):
        summarize_generalization({"loss": 1.0}, {"loss": 1.2}, max_loss_gap=-1)
    with pytest.raises(ValueError, match="finite"):
        summarize_generalization({"loss": 1.0}, {"loss": float("nan")})

 
def test_checkpoint_comparison_rejects_nonfinite_metrics_and_negative_tokens():
    with pytest.raises(ValueError, match="finite"):
        compare_evaluation_results({"bad": {"loss": float("nan"), "perplexity": 2}})
    with pytest.raises(ValueError, match="token count"):
        compare_evaluation_results({"bad": {"loss": 1, "perplexity": 2, "tokens": -1}})


def test_generalization_rejects_nonfinite_gap_threshold():
    with pytest.raises(ValueError, match="finite"):
        summarize_generalization({"loss": 1}, {"loss": 2}, max_loss_gap=float("inf"))


def test_generalization_rejects_missing_or_non_numeric_losses():
    with pytest.raises(ValueError, match="numeric loss"):
        summarize_generalization({}, {"loss": 1.0})
    with pytest.raises(ValueError, match="numeric loss"):
        summarize_generalization({"loss": 1.0}, {"loss": None})


def test_evaluation_rejects_out_of_vocabulary_input_ids():
    model = tiny_model()
    input_ids = torch.tensor([[int(model.cfg["vocab_size"])]])
    with pytest.raises(ValueError, match="input_ids contain token IDs outside"):
        evaluate_perplexity(model, [{"input_ids": input_ids, "labels": torch.tensor([[0]])}])


def test_evaluation_rejects_non_integer_labels():
    model = FixedLogitsModel([1.0, 0.0])
    with pytest.raises(ValueError, match="labels must contain integer"):
        evaluate_perplexity(model, [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[0.5]])}])


def test_evaluation_rejects_out_of_vocabulary_labels():
    model = FixedLogitsModel([1.0, 0.0])
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        evaluate_perplexity(model, [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[2]])}])


def test_evaluation_rejects_nonfinite_logits():
    model = FixedLogitsModel([float("nan"), 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_perplexity(model, [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[0]])}])


def test_evaluation_rejects_logits_vocabulary_mismatch():
    class MismatchedVocab(nn.Module):
        cfg = {"vocab_size": 2}

        def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros(*token_ids.shape, 3)

    with pytest.raises(ValueError, match="logits vocabulary size"):
        evaluate_perplexity(
            MismatchedVocab(),
            [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[0]])}],
        )


def test_compare_evaluation_results_rejects_zero_token_reports():
    with pytest.raises(ValueError, match="token count"):
        compare_evaluation_results({"empty": {"loss": 1.0, "perplexity": 2.0, "tokens": 0}})



def test_evaluation_accepts_int32_token_tensors():
    model = FixedLogitsModel([2.0, 0.0])
    result = evaluate_perplexity(
        model,
        [{
            "input_ids": torch.tensor([[0]], dtype=torch.int32),
            "labels": torch.tensor([[0]], dtype=torch.int32),
        }],
    )
    assert result["tokens"] == 1
    assert result["accuracy"] == 1.0


def test_evaluation_restores_mode_when_model_vocab_config_is_invalid():
    class InvalidVocabModel(FixedLogitsModel):
        cfg = {"vocab_size": "not-an-integer"}

    model = InvalidVocabModel([1.0, 0.0])
    model.train()
    with pytest.raises(ValueError, match="vocab_size must be a positive integer"):
        evaluate_perplexity(
            model,
            [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[0]])}],
        )
    assert model.training is True


@pytest.mark.parametrize("tokens", [1.5, True, "10"])
def test_checkpoint_comparison_rejects_non_integer_token_counts(tokens):
    with pytest.raises(ValueError, match="token count"):
        compare_evaluation_results({
            "checkpoint": {"loss": 1.0, "perplexity": 2.0, "tokens": tokens}
        })



@pytest.mark.parametrize("vocab_size", [0, -1, 2.5, True])
def test_evaluation_rejects_non_integer_or_nonpositive_model_vocab(vocab_size):
    class InvalidConfigModel(FixedLogitsModel):
        cfg = {"vocab_size": vocab_size}

    model = InvalidConfigModel([1.0, 0.0])
    with pytest.raises(ValueError, match="vocab_size must be a positive integer"):
        evaluate_perplexity(
            model,
            [{"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[0]])}],
        )


@pytest.mark.parametrize("threshold", [True, "0.5"])
def test_generalization_rejects_non_numeric_threshold_types(threshold):
    with pytest.raises(ValueError, match="finite and non-negative"):
        summarize_generalization(
            {"loss": 1.0},
            {"loss": 1.1},
            max_loss_gap=threshold,
        )
