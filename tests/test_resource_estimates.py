import pytest
from cogitron.model.params import estimate_resource_requirements


def test_resource_estimates_scale_with_dtype():
    cfg = {"vocab_size": 100, "emb_dim": 32, "context_length": 64, "n_layers": 2}
    fp32 = estimate_resource_requirements(cfg, dtype_bytes=4)
    fp16 = estimate_resource_requirements(cfg, dtype_bytes=2)
    assert fp32["parameters"] == fp16["parameters"]
    assert fp32["parameter_bytes"] == 2 * fp16["parameter_bytes"]
    assert fp32["training_state_bytes_estimate"] > fp32["parameter_bytes"]


def test_resource_estimate_rejects_unknown_dtype():
    with pytest.raises(ValueError, match="dtype_bytes"):
        estimate_resource_requirements({"vocab_size": 10, "emb_dim": 8, "context_length": 8, "n_layers": 1}, dtype_bytes=3)
