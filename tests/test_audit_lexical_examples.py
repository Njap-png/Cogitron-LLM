import json

from scripts.audit_lexical_examples import audit_examples


def _example(example_id, split, task="definition", **updates):
    row = {
        "example_id": example_id,
        "task": task,
        "prompt": "What does the word bright mean?",
        "response": "Giving out much light.",
        "word": "bright",
        "source": "open_english_wordnet",
        "source_url": "https://en-word.net/downloads",
        "license": "CC-BY-4.0",
        "attribution": (
            "Open English WordNet, "
            "https://github.com/globalwordnet/english-wordnet, CC BY 4.0"
        ),
        "split": split,
        "training_eligible": True,
    }
    row.update(updates)
    return row


def test_audit_counts_rows_and_writes_stratified_sample(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "reports"
    source.mkdir()
    rows = {
        "train": [
            _example("a", "train"),
            _example(
                "b",
                "train",
                task="usage",
                prompt="Use bright in a sentence.",
                response="The sky was blue.",
            ),
        ],
        "validation": [_example("c", "validation")],
        "test": [_example("d", "test", task="definition", response="Bright means bright.")],
    }
    for split, items in rows.items():
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in items),
            encoding="utf-8",
        )

    report = audit_examples(source, output, sample_per_stratum=1)

    assert report["status"] == "passed"
    assert report["total_examples"] == 4
    assert report["unique_ids"] == 4
    assert report["examples_by_split"] == {
        "train": 2,
        "validation": 1,
        "test": 1,
    }
    assert report["heuristic_quality_flags"]["usage_missing_target_word"] == 1
    assert report["heuristic_quality_flags"]["possibly_circular_definition"] == 1
    sample = (output / "lexical_example_review_sample.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(sample) == 4
    assert (output / "lexical_example_quality_audit.json").is_file()


def test_audit_fails_on_provenance_and_cross_split_leakage(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "reports"
    source.mkdir()
    rows = {
        "train": [_example("a", "train", word="Bright")],
        "validation": [_example("b", "validation", word="bright", license="OTHER")],
        "test": [],
    }
    for split, items in rows.items():
        (source / f"{split}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in items),
            encoding="utf-8",
        )

    report = audit_examples(source, output)

    assert report["status"] == "failed"
    assert report["structural_counts"]["cross_split_lemmas"] == 1
    assert report["structural_counts"]["license_mismatches"] == 1
