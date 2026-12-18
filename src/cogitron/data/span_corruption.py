"""T5-style span-corruption dataset and collator for encoder-decoder pretraining.

Sentinel IDs are supplied explicitly: this module never assumes the tokenizer
already contains T5 special tokens or mutates a shared tokenizer.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
from torch.utils.data import Dataset as TorchDataset


class TokenSequenceDataset(TorchDataset):
    """Simple dataset of token-ID sequences suitable for span corruption."""

    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self.sequences = [
            torch.as_tensor(sequence, dtype=torch.long)
            for sequence in sequences
            if len(sequence) >= 2
        ]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.sequences[index]}


def _random_partition(total: int, parts: int, generator: torch.Generator | None) -> list[int]:
    """Partition total into positive integer lengths, randomly but exactly."""
    if parts <= 0 or total < parts:
        raise ValueError("cannot partition total into the requested positive segments")
    if parts == 1:
        return [total]
    cuts = torch.randperm(total - 1, generator=generator)[: parts - 1] + 1
    cuts = sorted(int(value) for value in cuts.tolist())
    points = [0, *cuts, total]
    return [points[i + 1] - points[i] for i in range(parts)]


class SpanCorruptionCollator:
    """Create T5 denoising pairs from token sequences.

    Each removed span is replaced by one sentinel in the source. The target is
    the ordered concatenation of sentinel + removed span, followed by EOS.
    """

    def __init__(
        self,
        *,
        sentinel_token_ids: Sequence[int],
        eos_token_id: int,
        pad_token_id: int,
        decoder_start_token_id: int,
        noise_density: float = 0.15,
        mean_noise_span_length: float = 3.0,
        max_source_length: int = 256,
        max_target_length: int = 256,
        vocab_size: int | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.sentinel_ids = [int(token) for token in sentinel_token_ids]
        self.eos_id = int(eos_token_id)
        self.pad_id = int(pad_token_id)
        self.decoder_start_id = int(decoder_start_token_id)
        self.noise_density = float(noise_density)
        self.mean_span = float(mean_noise_span_length)
        self.max_source_length = int(max_source_length)
        self.max_target_length = int(max_target_length)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None
        self.generator = generator

        if len(self.sentinel_ids) < 1 or len(set(self.sentinel_ids)) != len(self.sentinel_ids):
            raise ValueError("sentinel_token_ids must contain unique IDs")
        ids = [*self.sentinel_ids, self.eos_id, self.pad_id, self.decoder_start_id]
        if any(token < 0 for token in ids):
            raise ValueError("special token IDs must be non-negative")
        if self.vocab_size is not None and any(token >= self.vocab_size for token in ids):
            raise ValueError("special token ID is outside vocab_size")
        if not 0.0 < self.noise_density < 1.0:
            raise ValueError("noise_density must be strictly between 0 and 1")
        if self.pad_id == self.eos_id:
            raise ValueError("pad_token_id must be distinct from eos_token_id")
        if self.mean_span <= 0:
            raise ValueError("mean_noise_span_length must be greater than 0")
        if self.max_source_length < 2 or self.max_target_length < 2:
            raise ValueError("maximum source and target lengths must be at least 2")

    def _corrupt(self, raw: Sequence[int]) -> tuple[list[int], list[int]]:
        tokens = [int(token) for token in raw[: self.max_source_length]]
        if any(token < 0 for token in tokens):
            raise ValueError("input token IDs must be non-negative")
        if self.vocab_size is not None and any(token >= self.vocab_size for token in tokens):
            raise ValueError("input token ID is outside vocab_size")
        if len(tokens) < 2:
            tokens = tokens + [self.eos_id]
        length = len(tokens)
        noise_tokens = min(length - 1, max(1, int(round(length * self.noise_density))))
        noise_spans = min(noise_tokens, len(self.sentinel_ids),
                          max(1, int(round(noise_tokens / self.mean_span))))
        nonnoise_tokens = length - noise_tokens
        nonnoise_spans = min(nonnoise_tokens, noise_spans + 1)

        noise_lengths = _random_partition(noise_tokens, noise_spans, self.generator)
        nonnoise_lengths = _random_partition(nonnoise_tokens, nonnoise_spans, self.generator)

        # Interleave non-noise and noise runs, optionally beginning with noise.
        starts_with_noise = bool(torch.randint(0, 2, (), generator=self.generator).item())
        source: list[int] = []
        target: list[int] = []
        cursor = 0
        ni = zi = 0
        sentinel_index = 0
        while ni < len(nonnoise_lengths) or zi < len(noise_lengths):
            if starts_with_noise and zi < len(noise_lengths):
                span = noise_lengths[zi]
                source.append(self.sentinel_ids[sentinel_index])
                target.append(self.sentinel_ids[sentinel_index])
                target.extend(tokens[cursor : cursor + span])
                cursor += span
                zi += 1
                sentinel_index += 1
            if ni < len(nonnoise_lengths):
                span = nonnoise_lengths[ni]
                source.extend(tokens[cursor : cursor + span])
                cursor += span
                ni += 1
            if not starts_with_noise and zi < len(noise_lengths):
                span = noise_lengths[zi]
                source.append(self.sentinel_ids[sentinel_index])
                target.append(self.sentinel_ids[sentinel_index])
                target.extend(tokens[cursor : cursor + span])
                cursor += span
                zi += 1
                sentinel_index += 1
        target.append(self.eos_id)

        # Source corruption is shorter than the raw input. Target contains
        # removed tokens plus one sentinel per span and EOS.
        if len(source) > self.max_source_length or len(target) > self.max_target_length:
            raise ValueError(
                "corrupted example exceeds configured length; increase max_target_length "
                "or reduce max_source_length/noise_density"
            )
        return source, target

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if not batch:
            raise ValueError("cannot collate an empty batch")
        sources: list[list[int]] = []
        targets: list[list[int]] = []
        for item in batch:
            raw = item["input_ids"]
            if isinstance(raw, torch.Tensor):
                raw = raw.tolist()
            source, target = self._corrupt(raw)
            sources.append(source)
            targets.append(target)

        source_width = min(self.max_source_length, max(map(len, sources)))
        target_width = min(self.max_target_length, max(map(len, targets)))
        input_ids = torch.full((len(batch), source_width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), source_width), dtype=torch.bool)
        labels = torch.full((len(batch), target_width), -100, dtype=torch.long)
        decoder_input_ids = torch.full(
            (len(batch), target_width), self.pad_id, dtype=torch.long
        )
        decoder_attention_mask = torch.zeros((len(batch), target_width), dtype=torch.bool)

        for row, (source, target) in enumerate(zip(sources, targets)):
            source_len, target_len = len(source), len(target)
            input_ids[row, :source_len] = torch.tensor(source, dtype=torch.long)
            attention_mask[row, :source_len] = True
            labels[row, :target_len] = torch.tensor(target, dtype=torch.long)
            decoder_input_ids[row, 0] = self.decoder_start_id
            if target_len > 1:
                decoder_input_ids[row, 1:target_len] = torch.tensor(target[:-1], dtype=torch.long)
            decoder_attention_mask[row, :target_len] = True

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }


def build_span_corruption_dataset(
    path: str,
    tokenizer: Any,
    *,
    text_column: str = "text",
    chunk_length: int = 256,
) -> TokenSequenceDataset:
    """Load a saved HF/JSONL text dataset and tokenize it into fixed raw chunks."""
    from cogitron.data.dataset import load_text_dataset

    if chunk_length < 2:
        raise ValueError("chunk_length must be at least 2")
    dataset = load_text_dataset(path)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("tokenizer must define eos_token_id")
    sequences: list[list[int]] = []
    for row in dataset:
        value = row.get(text_column)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        ids = tokenizer.encode(text)
        if not ids:
            continue
        ids = ids + [int(eos_id)]
        for start in range(0, len(ids), chunk_length):
            chunk = ids[start : start + chunk_length]
            if len(chunk) >= 2:
                sequences.append(chunk)
    if not sequences:
        raise RuntimeError(f"no usable token sequences found in {path}")
    return TokenSequenceDataset(sequences)
