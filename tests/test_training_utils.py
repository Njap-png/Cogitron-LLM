import pytest
import torch

from cogitron.train.pretrain import (
    _atomic_torch_save,
    _capture_rng_state,
    _restore_rng_state,
    _calc_loss_batch,
    _rescale_partial_gradients,
    _validate_loop_intervals,
    _validate_training_settings,
)
from cogitron.utils import get_lr, resolve_device


def test_training_settings_require_positive_accumulation_and_clip_norm():
    _validate_training_settings(1, 1.0)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _validate_training_settings(0, 1.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        _validate_training_settings(1, 0.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        _validate_training_settings(1, float("inf"))


@pytest.mark.parametrize("name", ["eval_every", "save_every", "log_every"])
def test_training_loop_intervals_must_be_positive(name):
    values = {"eval_every": 10, "save_every": 10, "log_every": 10}
    values[name] = 0
    with pytest.raises(ValueError, match=name):
        _validate_loop_intervals(**values)


def test_partial_accumulation_rescales_gradients_to_actual_microbatch_count():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.tensor([[2.0]])

    _rescale_partial_gradients(model, grad_accum=4, microbatches=2)

    assert torch.equal(model.weight.grad, torch.tensor([[4.0]]))


def test_full_accumulation_window_is_not_rescaled():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.tensor([[2.0]])

    _rescale_partial_gradients(model, grad_accum=4, microbatches=4)

    assert torch.equal(model.weight.grad, torch.tensor([[2.0]]))


def test_cosine_schedule_warms_up_and_reaches_minimum():
    assert get_lr(0, max_steps=10, warmup_steps=2, lr=1.0) == pytest.approx(0.5)
    assert get_lr(9, max_steps=10, warmup_steps=2, lr=1.0) == pytest.approx(0.1)


def test_linear_schedule_reaches_configured_minimum():
    assert get_lr(9, max_steps=10, warmup_steps=0, lr=1.0,
                  schedule="linear", min_lr_ratio=0.2) == pytest.approx(0.2)


def test_constant_schedule_stays_at_peak_after_warmup():
    assert get_lr(8, max_steps=10, warmup_steps=2, lr=0.5,
                  schedule="constant") == pytest.approx(0.5)


def test_learning_rate_schedule_rejects_invalid_options():
    with pytest.raises(ValueError, match="lr_schedule"):
        get_lr(0, max_steps=10, warmup_steps=0, lr=1.0, schedule="exponential")
    with pytest.raises(ValueError, match="min_lr_ratio"):
        get_lr(0, max_steps=10, warmup_steps=0, lr=1.0, min_lr_ratio=1.5)


@pytest.mark.parametrize("kwargs, message", [
    ({"step": -1, "max_steps": 10, "warmup_steps": 0, "lr": 1.0}, "step"),
    ({"step": 0, "max_steps": 0, "warmup_steps": 0, "lr": 1.0}, "max_steps"),
    ({"step": 0, "max_steps": 10, "warmup_steps": 11, "lr": 1.0}, "warmup_steps"),
    ({"step": 0, "max_steps": 10, "warmup_steps": 0, "lr": 0.0}, "lr"),
    ({"step": 0, "max_steps": 10, "warmup_steps": 0, "lr": float("nan")}, "lr"),
])
def test_learning_rate_schedule_rejects_invalid_core_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        get_lr(**kwargs)


def test_resolve_device_validates_names_and_availability():
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("definitely-not-a-device")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")


def test_atomic_checkpoint_write_preserves_previous_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    original = b"previous-good-checkpoint"
    path.write_bytes(original)

    def fail_save(payload, destination):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="simulated disk failure"):
        _atomic_torch_save({"step": 2}, path)

    assert path.read_bytes() == original
    assert list(tmp_path.glob(".latest.pt.*.tmp")) == []


def test_atomic_checkpoint_write_replaces_file_after_success(tmp_path):
    path = tmp_path / "latest.pt"
    _atomic_torch_save({"step": 7}, path)

    assert torch.load(path, weights_only=True) == {"step": 7}
    assert list(tmp_path.glob(".latest.pt.*.tmp")) == []


class UnevenTokenModel(torch.nn.Module):
    def forward(self, input_ids):
        return torch.tensor([[[2.0, 0.0]]], dtype=torch.float32).expand(
            input_ids.size(0), input_ids.size(1), -1
        )


def test_loss_sum_reduction_ignores_padding_for_token_weighted_evaluation():
    model = UnevenTokenModel()
    inputs = torch.tensor([[0, 0, 0], [0, 0, 0]])
    labels = torch.tensor([[0, -100, -100], [0, 0, 0]])

    summed = _calc_loss_batch(inputs, labels, model, reduction="sum")
    mean = _calc_loss_batch(inputs, labels, model)

    assert summed.item() == pytest.approx(mean.item() * 4)
    expected = torch.nn.functional.cross_entropy(
        torch.tensor([[2.0, 0.0]]).expand(4, 2), torch.zeros(4, dtype=torch.long)
    )
    assert mean.item() == pytest.approx(expected.item())



def test_rng_checkpoint_state_restores_python_numpy_and_torch():
    import random
    import numpy as np

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    state = _capture_rng_state()

    expected = (random.random(), float(np.random.random()), torch.rand(3))
    _restore_rng_state(state)
    actual = (random.random(), float(np.random.random()), torch.rand(3))

    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


def test_rng_restore_ignores_partial_or_malformed_state():
    # Older checkpoints may not carry every RNG stream; resume must still work.
    _restore_rng_state(None)
    _restore_rng_state({})
    _restore_rng_state({"python": 1, "numpy": 2})
    _restore_rng_state({"python": object(), "numpy": object(), "torch": object()})


def test_checkpoint_payload_persists_scheduler_and_rng_state(tmp_path):
    from cogitron.train.pretrain import save_checkpoint

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    # The checkpoint writer only relies on model.cfg for metadata.
    model.cfg = {"emb_dim": 2, "context_length": 4, "n_layers": 1, "vocab_size": 8}
    path = tmp_path / "resume.pt"

    save_checkpoint(
        path, model, optimizer, 12, {},
        scheduler_state={"step": 12, "schedule": "cosine"},
    )
    saved = torch.load(path, weights_only=False)

    assert saved["scheduler_state"] == {"step": 12, "schedule": "cosine"}
    assert {"python", "numpy", "torch"} <= saved["rng_state"].keys()
    assert saved["optimizer_state"]


def test_evaluate_restores_model_mode_on_success_and_error():
    from cogitron.train.pretrain import evaluate

    model = UnevenTokenModel()
    model.train()
    batch = {"input_ids": torch.zeros((1, 1), dtype=torch.long),
             "labels": torch.zeros((1, 1), dtype=torch.long)}
    evaluate(model, [batch], torch.device("cpu"))
    assert model.training is True

    model.eval()
    with pytest.raises(KeyError):
        evaluate(model, [{}], torch.device("cpu"))
    assert model.training is False


def test_evaluate_rejects_batches_without_valid_targets():
    from cogitron.train.pretrain import evaluate

    model = UnevenTokenModel()
    batch = {
        "input_ids": torch.zeros((1, 2), dtype=torch.long),
        "labels": torch.full((1, 2), -100, dtype=torch.long),
    }
    with pytest.raises(RuntimeError, match="no valid target tokens"):
        evaluate(model, [batch], torch.device("cpu"))


@pytest.mark.parametrize("values", [
    (2, 2, float("nan"), 0.1, 0.0),
    (2, 2, 0.5, float("inf"), 0.0),
    (2, 2, 0.5, 0.1, float("nan")),
])
def test_plateau_settings_reject_nonfinite_values(values):
    from cogitron.train.pretrain import _validate_plateau_settings

    early, plateau, factor, scale, delta = values
    with pytest.raises(ValueError, match="finite"):
        _validate_plateau_settings(early_patience=early, plateau_patience=plateau,
                                    factor=factor, min_scale=scale, min_delta=delta)


def test_checkpoint_step_distinguishes_missing_from_corrupt(tmp_path):
    from cogitron.train.pretrain import checkpoint_step

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a torch checkpoint")
    with pytest.raises(ValueError, match="Cannot read checkpoint step"):
        checkpoint_step(corrupt)

    invalid = tmp_path / "invalid.pt"
    torch.save({"step": -3}, invalid)
    with pytest.raises(ValueError, match="negative"):
        checkpoint_step(invalid)


def test_checkpoint_validation_rejects_incomplete_and_invalid_payloads(tmp_path):
    from cogitron.train.pretrain import _validate_checkpoint_payload

    with pytest.raises(ValueError, match="model_cfg"):
        _validate_checkpoint_payload({"model_state": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="model_state"):
        _validate_checkpoint_payload({"model_cfg": {}}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="non-negative"):
        _validate_checkpoint_payload({"model_cfg": {}, "model_state": {}, "step": -1}, tmp_path / "bad.pt")


def test_save_checkpoint_rejects_invalid_step(tmp_path):
    from cogitron.train.pretrain import save_checkpoint

    model = torch.nn.Linear(2, 2)
    model.cfg = {"emb_dim": 2, "context_length": 4, "n_layers": 1, "vocab_size": 8}
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match="non-negative integer"):
        save_checkpoint(tmp_path / "bad.pt", model, optimizer, -1, {})



@pytest.mark.parametrize("step", [1.5, True, "2"])
def test_checkpoint_step_rejects_non_integer_step_values(tmp_path, step):
    from cogitron.train.pretrain import checkpoint_step

    path = tmp_path / "invalid-step.pt"
    torch.save({"step": step}, path)
    with pytest.raises(ValueError, match="non-negative integer"):
        checkpoint_step(path)


@pytest.mark.parametrize("step", [1.5, True, "2"])
def test_checkpoint_payload_rejects_non_integer_step_values(tmp_path, step):
    from cogitron.train.pretrain import _validate_checkpoint_payload

    with pytest.raises(ValueError, match="non-negative integer"):
        _validate_checkpoint_payload(
            {"model_cfg": {}, "model_state": {}, "step": step},
            tmp_path / "invalid-step.pt",
        )
