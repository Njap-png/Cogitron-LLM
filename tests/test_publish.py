"""Model card rendering for Hugging Face publishing."""

from __future__ import annotations

from cogitron.publish import build_model_card

SIDECAR = {
    "step": 440,
    "model_cfg": {
        "vocab_size": 50257,
        "context_length": 64,
        "emb_dim": 128,
        "n_heads": 4,
        "n_layers": 2,
    },
    "params": {"total": 13_270_016},
}


def test_model_card_contains_checkpoint_facts() -> None:
    card = build_model_card(
        SIDECAR,
        {"step": 440, "val_loss": 0.003111, "train_loss": 0.009547},
        "user/Cogitron-LLM",
    )
    assert card.startswith("---\n")
    assert "library_name: transformers" in card
    assert "pipeline_tag: text-generation" in card
    assert "| Step | 440 |" in card
    assert "13,270,016" in card
    assert "2 layers · 128 dim · 4 heads · context 64" in card
    assert "0.003111" in card
    assert "AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)" in card
    assert "https://huggingface.co/user/Cogitron-LLM" in card


def test_model_card_adds_dataset_metadata() -> None:
    card = build_model_card(SIDECAR, {}, "user/Cogitron-LLM", dataset="roneneldan/TinyStories")
    assert "datasets:\n- roneneldan/TinyStories" in card
    assert "roneneldan/TinyStories" in card


def test_model_card_handles_missing_metrics() -> None:
    card = build_model_card(SIDECAR, {}, None)
    assert "| Validation loss | — |" in card
