"""Paired prompt-to-response data for supervised encoder-decoder training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class PromptResponseDataset(Dataset):
    def __init__(self, path: str, tokenizer: Any, *, max_source_length: int, max_target_length: int):
        self.rows: list[tuple[list[int], list[int]]] = []
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("tokenizer must define EOS")
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if not row.get("training_eligible", True):
                    continue
                prompt = str(row.get("prompt", "")).strip()
                response = str(row.get("response", "")).strip()
                if not prompt or not response:
                    continue
                # Preserve the beginning of both fields. The tokenizer wrapper truncates from
                # the left when max_length is passed, silently dropping useful prefixes.
                source = tokenizer.encode(prompt)[:max_source_length]
                target = tokenizer.encode(response)[: max_target_length - 1]
                if source and target:
                    self.rows.append((source, target + [int(eos_id)]))
        if not self.rows:
            raise ValueError(f"No usable prompt/response pairs in {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        source, target = self.rows[index]
        return {"input_ids": source, "labels": target}


class PromptResponseCollator:
    def __init__(self, *, pad_token_id: int, decoder_start_token_id: int):
        self.pad_id = int(pad_token_id)
        self.start_id = int(decoder_start_token_id)
        if self.pad_id < 0 or self.start_id < 0:
            raise ValueError("PAD and decoder-start IDs must be non-negative")

    def __call__(self, rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        if not rows:
            raise ValueError("cannot collate an empty batch")
        source_width = max(len(row["input_ids"]) for row in rows)
        target_width = max(len(row["labels"]) for row in rows)
        input_ids = torch.full((len(rows), source_width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), source_width), dtype=torch.bool)
        labels = torch.full((len(rows), target_width), -100, dtype=torch.long)
        decoder_input_ids = torch.full((len(rows), target_width), self.pad_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros((len(rows), target_width), dtype=torch.bool)
        for i, row in enumerate(rows):
            source, target = row["input_ids"], row["labels"]
            input_ids[i, :len(source)] = torch.tensor(source)
            attention_mask[i, :len(source)] = True
            labels[i, :len(target)] = torch.tensor(target)
            decoder_input_ids[i, 0] = self.start_id
            if len(target) > 1:
                decoder_input_ids[i, 1:len(target)] = torch.tensor(target[:-1])
            decoder_attention_mask[i, :len(target)] = True
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }
