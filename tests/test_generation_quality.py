from cogitron.generation_quality import audit_generation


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
