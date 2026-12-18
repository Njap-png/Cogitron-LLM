import torch
import torch.nn.functional as F

from cogitron.data.span_corruption import SpanCorruptionCollator
from cogitron.model.seq2seq import CogitronSeq2Seq
from cogitron.train.seq2seq_pretrain import generate_seq2seq


def tiny_config():
    return {
        "vocab_size": 100,
        "emb_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 4,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "ffn_dim": 64,
        "max_source_length": 16,
        "max_target_length": 16,
        "drop_rate": 0.0,
        "use_rope": True,
        "tie_embeddings": True,
        "moe_experts": 0,
    }


def test_span_corruption_batch_trains_seq2seq_and_generates():
    torch.manual_seed(21)
    collator = SpanCorruptionCollator(
        sentinel_token_ids=[90, 91, 92, 93],
        eos_token_id=2,
        pad_token_id=0,
        decoder_start_token_id=0,
        noise_density=0.3,
        mean_noise_span_length=2.0,
        max_source_length=16,
        max_target_length=16,
        vocab_size=100,
    )
    batch = collator([{"input_ids": list(range(10, 20))}])
    model = CogitronSeq2Seq(tiny_config())
    result = model(
        batch["input_ids"],
        batch["decoder_input_ids"],
        attention_mask=batch["attention_mask"],
        decoder_attention_mask=batch["decoder_attention_mask"],
    )
    loss = F.cross_entropy(
        result["logits"].flatten(0, 1),
        batch["labels"].flatten(),
        ignore_index=-100,
    ) + result["aux_loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert model.shared_embeddings.weight.grad is not None

    generated = generate_seq2seq(
        model,
        batch["input_ids"],
        decoder_start_token_id=0,
        eos_token_id=2,
        attention_mask=batch["attention_mask"],
        max_new_tokens=4,
    )
    assert generated.shape[0] == 1
    assert 2 <= generated.shape[1] <= 5
