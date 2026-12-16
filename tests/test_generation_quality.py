import pytest

from cogitron.generation_quality import audit_generation, audit_generation_suite


def test_generation_audit_flags_empty_output():
    report = audit_generation("Write a story", "")
    assert report["status"] == "warn"
    assert "empty_output" in report["warnings"]


def test_generation_audit_flags_repetitive_and_prompt_echo_output():
    report = audit_generation("hello world", "hello world hello world hello world")
    assert report["status"] == "warn"
    assert report["prompt_echo"] is True
    assert "excessive_ngram_repetition" in report["warnings"]


def test_generation_audit_accepts_nonempty_varied_output():
    report = audit_generation("Tell me a story", "A small fox crossed the quiet meadow at sunrise.")
    assert report["status"] == "pass"

 
def test_fixed_generation_suite_aggregates_regressions():
    report = audit_generation_suite([
        {"prompt": "Tell a story", "output": "A fox ran through the green forest."},
        {"prompt": "Repeat", "output": ""},
    ])
    assert report["case_count"] == 2
    assert report["passed"] == 1
    assert report["warned"] == 1
    assert report["status"] == "warn"


def test_generation_suite_rejects_empty_or_incomplete_cases():
    with pytest.raises(ValueError, match="At least one"):
        audit_generation_suite([])
    with pytest.raises(ValueError, match="requires prompt and output"):
        audit_generation_suite([{"prompt": "Hello"}])


@pytest.mark.parametrize("ngram_size", [0, -1, 2.5, True])
def test_generation_audit_rejects_invalid_ngram_sizes(ngram_size):
    with pytest.raises(ValueError, match="positive integer"):
        audit_generation("prompt", "some varied output words", ngram_size=ngram_size)
