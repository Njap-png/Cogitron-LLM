import importlib.util
import json
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_lexical_examples.py"
)
SPEC = importlib.util.spec_from_file_location("audit_lexical_examples", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load audit script from {SCRIPT_PATH}")
AUDIT_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT_MODULE)
audit_examples = AUDIT_MODULE.audit_examples


def _row(example_id: str, split: str, word: str) -> dict[str, object]:
    return {
        "example_id": example_id,
        "task": "definition",
        "prompt": f"What does {word} mean?",
        "response": "A small test definition.",
        "word": word,
        "definition": "A small animal.",
        "source": "nonkid",
        "source_url": "https://nonkid.com",
        "license": "CC-BY-4.0",
        "attribution": "Data: Nonkid (https://nonkid.com), CC BY 4.0",
        "split": split,
        "training_eligible": True,
    }


def _write_splits(input_dir: Path, rows: dict[str, list[dict[str, object]]]) -> None:
    input_dir.mkdir(parents=True)
    for split, examples in rows.items():
        path = input_dir / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in examples),
            encoding="utf-8",
        )


def test_audit_accepts_valid_rows_and_writes_review_sample(tmp_path: Path) -> None:
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    _write_splits(
        input_dir,
        {
            "train": [_row("train-1", "train", "fox")],
            "validation": [_row("validation-1", "validation", "otter")],
            "test": [_row("test-1", "test", "badger")],
        },
    )
    report = audit_examples(input_dir, output_dir, sample_per_stratum=2)
    assert report["status"] == "passed"
    assert report["total_examples"] == 3
    assert report["unique_ids"] == 3
    assert report["unique_lemmas"] == 3
    sample_path = output_dir / "lexical_example_review_sample.jsonl"
    assert sample_path.is_file()
    assert len(sample_path.read_text(encoding="utf-8").splitlines()) == 3
    assert (output_dir / "lexical_example_quality_audit.json").is_file()


def test_audit_flags_lemma_leakage_between_splits(tmp_path: Path) -> None:
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    _write_splits(
        input_dir,
        {
            "train": [_row("train-1", "train", "fox")],
            "validation": [_row("validation-1", "validation", "fox")],
            "test": [_row("test-1", "test", "badger")],
        },
    )
    report = audit_examples(input_dir, output_dir)
    assert report["status"] == "failed"
    assert report["structural_counts"]["cross_split_lemmas"] == 1


def test_usage_fragments_are_classified_not_marked_bad_for_missing_word_or_period(tmp_path: Path):
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    usage = {
        **_row("usage-1", "test", "miss"),
        "task": "usage",
        "prompt": "What source example illustrates the use of 'miss'?",
        "response": "missed the train by two minutes",
        "usage_example_kind": "phrase_or_fragment",
    }
    _write_splits(
        input_dir,
        {
            "train": [_row("train-1", "train", "fox")],
            "validation": [_row("validation-1", "validation", "otter")],
            "test": [usage],
        },
    )
    report = audit_examples(input_dir, output_dir)
    assert report["status"] == "passed"
    assert report["usage_example_kinds"] == {"phrase_or_fragment": 1}


def test_definition_headword_is_not_automatically_circular():
    assert AUDIT_MODULE._quality_flags({
        "task": "definition",
        "word": "possess",
        "response": "Possess means to have or own something.",
    }) == []



def test_audit_exports_every_heuristic_flagged_row(tmp_path: Path) -> None:
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    circular = {
        **_row("circular-1", "train", "echo"),
        "response": "Echo means echo.",
    }
    _write_splits(
        input_dir,
        {
            "train": [circular],
            "validation": [_row("validation-1", "validation", "otter")],
            "test": [_row("test-1", "test", "badger")],
        },
    )
    report = audit_examples(input_dir, output_dir)
    flagged_path = output_dir / "lexical_example_flagged_review.jsonl"
    flagged = [json.loads(line) for line in flagged_path.read_text(encoding="utf-8").splitlines()]
    assert report["heuristic_flagged_rows"] == 1
    assert report["flagged_review_rows_exported"] == 1
    assert report["flagged_review_rows_file"] == str(flagged_path)
    assert flagged[0]["flags"] == ["explicitly_circular_definition"]
    assert flagged[0]["example"]["example_id"] == "circular-1"


def test_structured_relation_terms_preserve_commas_and_avoid_substring_false_positive():
    row = {
        "task": "synonym",
        "word": "Duke of Cumberland",
        "response": "Butcher, Duke of Cumberland",
        "relation_terms": ["Butcher, Duke of Cumberland", "Cumberland"],
        "definition": "An English general.",
    }
    assert AUDIT_MODULE._quality_flags(row) == []


def test_structured_relation_terms_detect_casefolded_duplicates():
    row = {
        "task": "synonym",
        "word": "period before noon",
        "response": "AM, am",
        "relation_terms": ["AM", "am"],
        "definition": "The period before noon.",
    }
    assert AUDIT_MODULE._quality_flags(row) == ["duplicate_relation_terms"]


def test_short_structured_abbreviation_is_not_flagged():
    row = {
        "task": "synonym",
        "word": "Alcoholics Anonymous",
        "response": "AA",
        "relation_terms": ["AA"],
        "definition": "An organization providing a support group.",
    }
    assert AUDIT_MODULE._quality_flags(row) == []


def test_generator_deduplicates_relation_terms_case_insensitively():
    from importlib.util import module_from_spec, spec_from_file_location

    generator_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "generate_lexical_examples.py"
    )
    spec = spec_from_file_location("generate_lexical_examples", generator_path)
    assert spec is not None and spec.loader is not None
    generator = module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert generator.clean_relation_terms(["AM", "am", "ante meridiem"]) == [
        "AM", "ante meridiem"
    ]