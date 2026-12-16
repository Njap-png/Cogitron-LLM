import pytest
import torch
from cogitron.model.gpt import GPTModel, generate_text_stream


def tiny_model() -> GPTModel:
    return GPTModel({"vocab_size": 5, "context_length": 16, "emb_dim": 8,
                     "n_heads": 2, "n_layers": 1, "drop_rate": 0.0}).eval()


def test_stream_yields_tokens_incrementally():
    model = GPTModel({"vocab_size": 13, "context_length": 16, "emb_dim": 16,
                      "n_heads": 4, "n_layers": 1, "drop_rate": 0.0,
                      "position_embedding": "rope", "norm_type": "rmsnorm"}).eval()
    tokens = list(generate_text_stream(model, torch.tensor([[1, 2]]), 3, 16, temperature=0))
    assert len(tokens) == 3
    assert all(t.shape == (1, 1) for t in tokens)


def test_stream_honors_stop_sequence():
    class Fixed(torch.nn.Module):
        def forward(self, ids):
            logits = torch.zeros(ids.size(0), ids.size(1), 5)
            logits[..., 3] = 10
            return logits
    tokens = list(generate_text_stream(Fixed(), torch.tensor([[1]]), 8, 16,
                                       temperature=0, stop_sequences=[[3, 3]]))
    assert len(tokens) == 2


@pytest.mark.parametrize("kwargs, message", [
    ({"eos_id": 5}, "eos_id"),
    ({"stop_sequences": [[0, 5]]}, "stop_sequences"),
    ({"stop_sequences": [[-1]]}, "stop_sequences"),
])
def test_stream_rejects_special_token_ids_outside_vocabulary(kwargs, message):
    with pytest.raises(ValueError, match=message):
        list(generate_text_stream(tiny_model(), torch.tensor([[1]]), 1, 16, **kwargs))


def test_stream_rejects_invalid_lengths_and_context():
    with pytest.raises(ValueError, match="max_new_tokens"):
        list(generate_text_stream(tiny_model(), torch.tensor([[1]]), -1, 16))
    with pytest.raises(ValueError, match="context_length"):
        list(generate_text_stream(tiny_model(), torch.tensor([[1]]), 1, 17))
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        list(generate_text_stream(tiny_model(), torch.tensor([[5]]), 1, 16))
