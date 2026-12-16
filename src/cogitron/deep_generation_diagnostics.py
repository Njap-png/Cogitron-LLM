"""Pure helpers for deep generation diagnostics."""


def ending_category(text: str) -> str:
    s = text.rstrip()
    if not s:
        return "empty"
    if s.endswith((".", "!", "?")):
        return "terminal_punctuation"
    if s.endswith(('"', "'", "”", "’")):
        return "closing_quote"
    return "no_terminal_punctuation"


def length_bucket(n: int) -> str:
    if n < 128:
        return "under_128"
    if n < 256:
        return "128_to_255"
    if n < 512:
        return "256_to_511"
    return "512_plus"
