import torch

from cogitron.model.seq2seq import CogitronSeq2Seq


def tiny_config(**overrides):
    config = {
        "vocab_size": 32,
        "emb_dim": 8,
        "n_heads": 2,
        "n_kv_heads": 1,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "ffn_dim": 16,
        "max_source_length": 8,
        "max_target_length": 8,
        "drop_rate": 0.0,
        "use_rope": True,
        "tie_embeddings": True,
        "scale_tied_embeddings": True,
        "moe_experts": 0,
    }
    config.update(overrides)
    return config


def test_configured_pad_token_is_never_an_output_candidate():
    pad_id = 31
    model = CogitronSeq2Seq(tiny_config(pad_token_id=pad_id)).eval()
    source = torch.tensor([[4, 5, 6]])
    decoder = torch.tensor([[pad_id, 7]])
    source_mask = torch.ones_like(source, dtype=torch.bool)
    decoder_mask = torch.ones_like(decoder, dtype=torch.bool)

    with torch.no_grad():
        logits, _ = model.decode(decoder, model.encode(source, source_mask)[0],
                                 source_mask, decoder_mask)

    assert torch.all(logits[..., pad_id] == torch.finfo(logits.dtype).min)
    assert not torch.any(logits.argmax(dim=-1) == pad_id)


def test_legacy_config_without_pad_id_remains_compatible():
    model = CogitronSeq2Seq(tiny_config()).eval()
    source = torch.tensor([[4, 5]])
    decoder = torch.tensor([[0, 7]])
    source_mask = torch.ones_like(source, dtype=torch.bool)
    decoder_mask = torch.ones_like(decoder, dtype=torch.bool)

    with torch.no_grad():
        output = model(source, decoder, source_mask, decoder_mask)

    # Legacy configs retain the original output fields. The optional
    # encoder_memory field is additive and supports conditioning objectives.
    assert {"logits", "aux_loss"}.issubset(output)
    assert set(output) == {"logits", "aux_loss", "encoder_memory"}
    logits = output["logits"]
    assert logits.shape == (1, 2, 32)
    assert output["encoder_memory"].shape == (1, 2, 8)
    assert torch.isfinite(logits).all()
