from cogitron.generation_diagnostics import inspect_prompt, select_length_stratified_examples, text_statistics


class TinyTokenizer:
    eos_token_id = 99

    def encode(self, text, max_length=None):
        ids = [int(part) for part in text.split()]
        return ids[-max_length:] if max_length is not None else ids

    def decode(self, ids):
        return " ".join(str(token) for token in ids)


def test_inspect_prompt_reports_context_truncation_and_retained_suffix():
    result = inspect_prompt("1 2 3 4 5", TinyTokenizer(), 3)
    assert result["original_token_count"] == 5
    assert result["retained_token_count"] == 3
    assert result["was_truncated"] is True
    assert result["retained_prompt"] == "3 4 5"


def test_inspect_prompt_does_not_mark_short_prompt_truncated():
    result = inspect_prompt("1 2", TinyTokenizer(), 3)
    assert result["was_truncated"] is False
    assert result["retained_prompt"] == "1 2"


def test_text_statistics_reports_repeated_trigrams_and_sentence_end():
    result = text_statistics("The cat sat. The cat sat.")
    assert result["words"] == 6
    assert result["repeated_trigram_excess"] == 1
    assert result["ends_with_sentence_punctuation"] is True


def test_length_stratified_examples_are_ordered_and_include_statistics():
    rows = [{"text": "1"}, {"text": "1 2 3"}, {"text": "1 2"}, {"text": "1 2 3 4"}]
    result = select_length_stratified_examples(rows, TinyTokenizer(), count=3)
    assert [item["token_count"] for item in result] == [2, 3, 5]
    assert all("statistics" in item for item in result)


def test_length_stratified_examples_rejects_nonpositive_count():
    import pytest
    with pytest.raises(ValueError, match="count"):
        select_length_stratified_examples([], TinyTokenizer(), count=0)
