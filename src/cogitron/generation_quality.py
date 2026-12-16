"""Deterministic heuristics for catching obvious generation regressions."""
from __future__ import annotations

from collections import Counter


def audit_generation(prompt: str, output: str, *, ngram_size: int = 4,
                     max_repetition_ratio: float = 0.30) -> dict[str, object]:
    """Flag empty, prompt-copying, and highly repetitive generations.

    This is a lightweight regression signal, not a semantic quality score.
    """
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    if not 0.0 <= max_repetition_ratio <= 1.0:
        raise ValueError("max_repetition_ratio must be between 0 and 1")
    words = output.split()
    ngrams = [tuple(words[i:i + ngram_size]) for i in range(max(0, len(words) - ngram_size + 1))]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    repetition_ratio = repeated / max(1, len(ngrams))
    normalized_prompt = " ".join(prompt.lower().split())
    normalized_output = " ".join(output.lower().split())
    prompt_copy = bool(normalized_prompt and normalized_prompt in normalized_output)
    warnings = []
    if not output.strip():
        warnings.append("empty_output")
    if repetition_ratio > max_repetition_ratio:
        warnings.append("excessive_ngram_repetition")
    if prompt_copy and len(normalized_output) <= len(normalized_prompt) * 1.25:
        warnings.append("mostly_prompt_echo")
    return {"status": "warn" if warnings else "pass", "word_count": len(words),
            "ngram_repetition_ratio": repetition_ratio, "prompt_echo": prompt_copy,
            "warnings": warnings}

 
def audit_generation_suite(cases: list[dict[str, str]], **audit_options: object) -> dict[str, object]:
    """Audit a fixed prompt/output regression suite and aggregate failures."""
    if not cases:
        raise ValueError("At least one generation case is required")
    results = []
    for index, case in enumerate(cases):
        if "prompt" not in case or "output" not in case:
            raise ValueError(f"Generation case {index} requires prompt and output")
        report = audit_generation(case["prompt"], case["output"], **audit_options)
        results.append({"index": index, **report})
    failed = sum(result["status"] != "pass" for result in results)
    return {"status": "warn" if failed else "pass", "case_count": len(results),
            "passed": len(results) - failed, "warned": failed, "results": results}
