import torch

from cogitron.model.layers import MultiHeadAttention


def test_scaled_dot_product_attention_preserves_shape_and_gradients():
    attention = MultiHeadAttention(
        d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=2
    )
    inputs = torch.randn(2, 5, 8, requires_grad=True)

    output = attention(inputs)
    output.square().mean().backward()

    assert output.shape == (2, 5, 8)
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_causal_attention_does_not_leak_future_tokens():
    torch.manual_seed(7)
    attention = MultiHeadAttention(
        d_in=8, d_out=8, context_length=6, dropout=0.0, num_heads=2
    ).eval()
    first = torch.randn(1, 5, 8)
    changed_future = first.clone()
    changed_future[:, 3:] += 100.0

    with torch.no_grad():
        original_output = attention(first)
        changed_output = attention(changed_future)

    assert torch.allclose(original_output[:, :3], changed_output[:, :3], atol=1e-6)
