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
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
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
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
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
