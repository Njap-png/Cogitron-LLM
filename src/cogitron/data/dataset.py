from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from datasets import Dataset, load_from_disk
from torch.utils.data import Dataset as TorchDataset

from cogitron.data.tokenizer import CogitronTokenizer


class CausalLMDataset(TorchDataset):
    """Sliding-window next-token prediction dataset (book Ch. 2 / 5)."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: CogitronTokenizer,
        max_length: int,
        stride: int | None = None,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be at least 1")
        if stride is not None and stride < 1:
            raise ValueError("stride must be at least 1")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride or max_length
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        eos = tokenizer.eos_token_id
        for text in texts:
            ids = tokenizer.encode(text)
            if eos is not None:
                ids = ids + [eos]
            if len(ids) < 2:
                continue
            for i in range(0, max(1, len(ids) - 1), self.stride):
                chunk = ids[i : i + max_length + 1]
                if len(chunk) < 2:
                    continue
                input_chunk = chunk[:-1]
                target_chunk = chunk[1:]
                # Pad inputs with EOS (or zero), but mask padded targets so
                # they do not contribute to the causal language-model loss.
                pad_id = eos if eos is not None else 0
                if len(input_chunk) < max_length:
                    pad_n = max_length - len(input_chunk)
                    input_chunk = input_chunk + [pad_id] * pad_n
                    target_chunk = target_chunk + [-100] * pad_n
                else:
                    input_chunk = input_chunk[:max_length]
                    target_chunk = target_chunk[:max_length]
                self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
                self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.input_ids[idx], "labels": self.target_ids[idx]}


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


def load_text_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    if (path / "dataset_info.json").exists() or (path / "state.json").exists():
        return load_from_disk(str(path))
    # jsonl fallback
    if path.is_file() and path.suffix == ".jsonl":
        return Dataset.from_json(str(path))
    raise FileNotFoundError(f"Expected HF save_to_disk folder or jsonl file: {path}")


def build_causal_dataset(
    path: str | Path,
    tokenizer: CogitronTokenizer,
    context_length: int,
    text_column: str = "text",
) -> CausalLMDataset:
    ds = load_text_dataset(path)
    texts = []
    for row in ds:
        val = row[text_column] if text_column in row else None
        if val is None:
            continue
        text = str(val).strip()
        if text:
            texts.append(text)
    return CausalLMDataset(texts, tokenizer, max_length=context_length, stride=context_length)
