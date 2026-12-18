import pytest
import torch

from cogitron.model.seq2seq import CogitronSeq2Seq, MultiHeadAttention
from cogitron.model.moe import Top1MoE


def config(**updates):
    cfg = {
        "vocab_size": 41,
        "emb_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "ffn_dim": 64,
        "max_source_length": 12,
        "max_target_length": 10,
        "drop_rate": 0.0,
        "use_rope": True,
        "tie_embeddings": True,
        "moe_experts": 0,
    }
    cfg.update(updates)
    return cfg


def test_encoder_decoder_forward_and_tied_weights():
    model = CogitronSeq2Seq(config()).eval()
    src = torch.randint(0, 41, (2, 7))
    tgt = torch.randint(0, 41, (2, 5))
    result = model(src, tgt)
    assert result["logits"].shape == (2, 5, 41)
    assert result["aux_loss"].ndim == 0
    assert model.lm_head.weight.data_ptr() == model.shared_embeddings.weight.data_ptr()


def test_gqa_attention_forward():
    attn = MultiHeadAttention(32, num_heads=4, num_kv_heads=2).eval()
    x = torch.randn(2, 6, 32)
    assert attn(x).shape == x.shape


def test_causal_decoder_does_not_see_future_tokens():
    torch.manual_seed(7)
    model = CogitronSeq2Seq(config(n_kv_heads=4)).eval()
    src = torch.randint(0, 41, (1, 6))
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 9, 8]])
    memory, _ = model.encode(src)
    a, _ = model.decode(first, memory)
    b, _ = model.decode(changed_future, memory)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-5, rtol=1e-5)


def test_padding_mask_is_respected_by_encoder():
    torch.manual_seed(11)
    model = CogitronSeq2Seq(config(n_kv_heads=4)).eval()
    src_a = torch.tensor([[1, 2, 3, 0, 0]])
    src_b = torch.tensor([[1, 2, 3, 8, 9]])
    mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    mem_a, _ = model.encode(src_a, mask)
    mem_b, _ = model.encode(src_b, mask)
    assert torch.allclose(mem_a[:, :3], mem_b[:, :3], atol=1e-5, rtol=1e-5)


def test_moe_returns_finite_loss_and_backpropagates():
    moe = Top1MoE(16, num_experts=4)
    x = torch.randn(2, 3, 16, requires_grad=True)
    y, aux = moe(x)
    (y.square().mean() + aux).backward()
    assert y.shape == x.shape
    assert torch.isfinite(aux)
    assert x.grad is not None


def test_invalid_gqa_configuration_fails_early():
    with pytest.raises(ValueError, match="divisible"):
        CogitronSeq2Seq(config(n_kv_heads=3))

def test_tied_embedding_output_scaling_is_explicit_and_exact():
    torch.manual_seed(23)
    unscaled = CogitronSeq2Seq(config(scale_tied_embeddings=False)).eval()
    scaled = CogitronSeq2Seq(config(scale_tied_embeddings=True)).eval()
    scaled.load_state_dict(unscaled.state_dict())
    source = torch.randint(0, 41, (2, 6))
    decoder = torch.randint(0, 41, (2, 4))
    raw = unscaled(source, decoder)["logits"]
    corrected = scaled(source, decoder)["logits"]
    assert torch.allclose(corrected, raw / (32 ** 0.5), atol=1e-6, rtol=1e-5)


def test_generation_modes_return_valid_sequences_and_never_emit_pad():
    from cogitron.train.seq2seq_pretrain import generate_seq2seq

    torch.manual_seed(31)
    model = CogitronSeq2Seq(config(max_target_length=8)).eval()
    source = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.ones_like(source, dtype=torch.bool)
    for strategy, options in [
        ("greedy", {}),
        ("beam", {"num_beams": 3}),
        ("sampling", {"temperature": 0.8, "top_k": 8, "top_p": 0.9}),
    ]:
        generated = generate_seq2seq(
            model, source, decoder_start_token_id=0, eos_token_id=2,
            pad_token_id=0, attention_mask=mask, max_new_tokens=5,
            strategy=strategy, **options,
        )
        assert generated.shape[0] == 2
        assert generated.shape[1] <= 6
        assert not torch.any(generated[:, 1:] == 0)
