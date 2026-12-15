import pytest
import torch
from cogitron.model.gpt import GPTModel
from cogitron.model.layers import RMSNorm, _apply_rope


def cfg(**updates):
    d = {"vocab_size": 31, "context_length": 16, "emb_dim": 16, "n_heads": 4,
         "n_layers": 2, "drop_rate": 0.0, "position_embedding": "rope", "norm_type": "rmsnorm"}
    d.update(updates)
    return d


def test_rope_rmsnorm_forward_matches_incremental_cache():
    torch.manual_seed(3)
    model = GPTModel(cfg()).eval()
    ids = torch.randint(0, 31, (2, 7))
    full = model(ids)
    prefix, cache = model.forward_with_cache(ids[:, :5])
    pieces = [prefix]
    for pos in range(5, 7):
        logits, cache = model.forward_with_cache(ids[:, pos:pos + 1], cache)
        pieces.append(logits)
    cached = torch.cat(pieces, dim=1)
    assert torch.allclose(full, cached, atol=1e-5, rtol=1e-5)
    assert isinstance(model.final_norm, RMSNorm)


def test_rope_requires_even_head_dimension():
    with pytest.raises(ValueError, match="even"):
        GPTModel(cfg(emb_dim=12, n_heads=3))


def test_rope_preserves_shape():
    x = torch.randn(2, 4, 5, 8)
    assert _apply_rope(x, torch.arange(5)).shape == x.shape


def test_legacy_config_still_supported():
    assert GPTModel(cfg(position_embedding="learned", norm_type="layernorm")).pos_emb.weight.shape == (16, 16)
