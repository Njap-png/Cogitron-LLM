"""Small, transparent diagnostics for prompts, continuations, and corpus examples.

These measurements are triage signals, not semantic quality scores.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\\s+")


def text_statistics(text: str) -> dict[str, Any]:
    words = WORD_RE.findall(text)
    normalized = [word.lower() for word in words]
    trigrams = [tuple(normalized[i:i + 3]) for i in range(max(0, len(normalized) - 2))]
    counts = Counter(trigrams)
    repeated_trigrams = sum(count - 1 for count in counts.values() if count > 1)
    sentences = [part.strip() for part in SENTENCE_RE.split(text.strip()) if part.strip()]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences_heuristic": len(sentences),
        "unique_word_ratio": round(len(set(normalized)) / max(1, len(normalized)), 4),
        "trigram_count": len(trigrams),
        "repeated_trigram_excess": repeated_trigrams,
        "trigram_repetition_ratio": round(repeated_trigrams / max(1, len(trigrams)), 4),
        "ends_with_sentence_punctuation": bool(text.rstrip().endswith((".", "!", "?", '"', "'"))),
    }


def inspect_prompt(prompt: str, tokenizer: Any, context_length: int) -> dict[str, Any]:
    if context_length < 1:
        raise ValueError("context_length must be positive")
    full_ids = tokenizer.encode(prompt)
    retained_ids = full_ids[-context_length:]
    decoded = tokenizer.decode(retained_ids)
    return {
        "original_token_count": len(full_ids),
        "retained_token_count": len(retained_ids),
        "was_truncated": len(full_ids) > context_length,
        "retained_prompt": decoded,
        "retained_prompt_roundtrip_exact": decoded == (prompt if len(full_ids) <= context_length else tokenizer.decode(full_ids[-context_length:])),
        "eos_token_id": tokenizer.eos_token_id,
    }


def select_length_stratified_examples(
    rows: Iterable[dict[str, Any]], tokenizer: Any, *, text_column: str = "text",
    count: int = 12,
) -> list[dict[str, Any]]:
    """Select examples across token-length quantiles without consulting the test split."""
    if count < 1:
        raise ValueError("count must be positive")
    examples = []
    for row_index, row in enumerate(rows):
        raw = row.get(text_column)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            examples.append({"row_index": row_index, "text": text, "token_count": len(tokenizer.encode(text)) + 1})
    if not examples:
        return []
    examples.sort(key=lambda item: (item["token_count"], item["row_index"]))
    chosen_indices = []
    for i in range(min(count, len(examples))):
        position = round(i * (len(examples) - 1) / max(1, min(count, len(examples)) - 1))
        chosen_indices.append(position)
    return [{**examples[position], "statistics": text_statistics(examples[position]["text"])}
            for position in chosen_indices]
