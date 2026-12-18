from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer
from transformers import AutoTokenizer, PreTrainedTokenizerBase


class CogitronTokenizer:
    """Tokenizer wrapper: GPT-2 (tiktoken via HF), arbitrary HF, or train BPE."""

    def __init__(
        self,
        backend: str,
        inner: Any,
        eos_token: str = "<|endoftext|>",
        pad_token: str | None = None,
    ) -> None:
        self.backend = backend
        self.inner = inner
        self.eos_token = eos_token
        self.pad_token = pad_token

    @property
    def vocab_size(self) -> int:
        if self.backend == "train_bpe":
            return self.inner.get_vocab_size()
        return len(self.inner)

    @property
    def eos_token_id(self) -> int | None:
        if self.backend == "train_bpe":
            return self.inner.token_to_id(self.eos_token)
        return getattr(self.inner, "eos_token_id", None)

    @property
    def pad_token_id(self) -> int | None:
        if self.pad_token is None:
            return None
        if self.backend == "train_bpe":
            return self.inner.token_to_id(self.pad_token)
        return getattr(self.inner, "pad_token_id", None)

    def ensure_pad_token(self, token: str = "<|pad|>") -> int:
        """Ensure PAD has its own ID, distinct from EOS, and return that ID."""
        current_id = self.pad_token_id
        if current_id is not None and current_id != self.eos_token_id:
            return int(current_id)
        if self.backend == "train_bpe":
            self.inner.add_special_tokens([token])
            self.pad_token = token
            pad_id = self.inner.token_to_id(token)
        else:
            self.inner.add_special_tokens({"pad_token": token})
            self.pad_token = token
            pad_id = self.inner.pad_token_id
        if pad_id is None or int(pad_id) == self.eos_token_id:
            raise ValueError("PAD token must have an ID distinct from EOS")
        return int(pad_id)

    def add_special_tokens(self, tokens: Sequence[str]) -> list[int]:
        """Add special tokens without changing existing token IDs.

        Returns IDs in the same order as ``tokens``. This is used to reserve
        sentinel IDs before constructing an encoder-decoder model, ensuring
        the embedding table covers the expanded vocabulary.
        """
        unique = list(dict.fromkeys(str(token) for token in tokens))
        if not unique or any(not token for token in unique):
            raise ValueError("tokens must contain non-empty special-token strings")
        if self.backend == "train_bpe":
            self.inner.add_special_tokens(unique)
            ids = [self.inner.token_to_id(token) for token in unique]
        else:
            self.inner.add_special_tokens({"additional_special_tokens": unique})
            ids = [self.inner.convert_tokens_to_ids(token) for token in unique]
        if any(token_id is None or int(token_id) < 0 for token_id in ids):
            raise ValueError("tokenizer failed to register every requested special token")
        return [int(token_id) for token_id in ids]

    def encode(self, text: str, *, max_length: int | None = None) -> list[int]:
        """Encode text, optionally keeping only the final max_length tokens."""
        if max_length is not None and max_length < 1:
            raise ValueError("max_length must be at least 1")
        if self.backend == "train_bpe":
            ids = self.inner.encode(text).ids
        elif getattr(self.inner, "backend_tokenizer", None) is not None:
            ids = self.inner.backend_tokenizer.encode(
                text, add_special_tokens=False
            ).ids
        else:
            ids = list(self.inner.encode(text, add_special_tokens=False))
        return ids[-max_length:] if max_length is not None else ids

    def decode(self, ids: Sequence[int]) -> str:
        ids = list(ids)
        if self.backend == "train_bpe":
            return self.inner.decode(ids)
        return self.inner.decode(ids, skip_special_tokens=False)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {"backend": self.backend, "eos_token": self.eos_token, "pad_token": self.pad_token}
        (directory / "cogitron_tokenizer.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.backend == "train_bpe":
            self.inner.save(str(directory / "tokenizer.json"))
            eos_id = self.inner.token_to_id(self.eos_token)
            fast_config: dict[str, Any] = {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": None,
                "pad_token": self.pad_token,
                "clean_up_tokenization_spaces": False,
            }
            if eos_id is not None:
                fast_config["bos_token"] = self.eos_token
                fast_config["eos_token"] = self.eos_token
            (directory / "tokenizer_config.json").write_text(
                json.dumps(fast_config, indent=2) + "\n", encoding="utf-8"
            )
        else:
            self.inner.save_pretrained(str(directory))

    @classmethod
    def load(cls, directory: str | Path) -> "CogitronTokenizer":
        directory = Path(directory)
        meta = json.loads((directory / "cogitron_tokenizer.json").read_text(encoding="utf-8"))
        backend = meta["backend"]
        eos = meta.get("eos_token", "<|endoftext|>")
        pad = meta.get("pad_token")
        if backend == "train_bpe":
            inner = Tokenizer.from_file(str(directory / "tokenizer.json"))
            return cls(backend, inner, eos_token=eos, pad_token=pad)
        inner = AutoTokenizer.from_pretrained(str(directory))
        return cls(backend, inner, eos_token=eos, pad_token=pad)

    @classmethod
    def from_config(cls, tok_cfg: dict[str, Any], texts: Iterable[str] | None = None) -> "CogitronTokenizer":
        backend = tok_cfg.get("backend", "tiktoken_gpt2")
        special = list(tok_cfg.get("special_tokens") or ["<|endoftext|>"])
        eos = special[0]
        if backend in ("tiktoken_gpt2", "hf"):
            name = "gpt2" if backend == "tiktoken_gpt2" else tok_cfg.get("hf_name", "gpt2")
            inner: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(name)
            if inner.eos_token is None:
                inner.add_special_tokens({"eos_token": eos})
            return cls("hf" if backend == "hf" else "tiktoken_gpt2", inner, eos_token=inner.eos_token or eos, pad_token=inner.pad_token)
        if backend == "train_bpe":
            if texts is None:
                raise ValueError("train_bpe requires an iterable of texts")
            tokenizer = Tokenizer(BPE(unk_token=None))
            tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tokenizer.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=int(tok_cfg.get("train_vocab_size", 32000)),
                min_frequency=int(tok_cfg.get("min_frequency", 2)),
                special_tokens=special,
                initial_alphabet=ByteLevel.alphabet(),
            )
            tokenizer.train_from_iterator(texts, trainer=trainer)
            return cls("train_bpe", tokenizer, eos_token=eos)
        raise ValueError(f"Unknown tokenizer backend: {backend}")
