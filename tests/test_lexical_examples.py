import json

import pytest

from scripts.evaluate_lexical_predictions import (
    evaluate_predictions,
    normalize,
    token_f1,
)
from scripts.generate_lexical_examples import (
    generate_examples,
    make_examples,
    split_for_word,
)


def row(**updates):
    data = {
        "id": "bright-1", "word": "bright", "part_of_speech": "adjective",
        "definition": "Giving out much light.", "example": "A bright morning.",
        "synonyms": ["shining", "brilliant"], "antonyms": ["dim"],
        "source": "open_english_wordnet", "source_url": "https://en-word.net/downloads",
        "license": "CC-BY-4.0",
        "attribution": "Open English WordNet, https://github.com/globalwordnet/english-wordnet, CC BY 4.0",
    }
    data.update(updates)
    return data


def test_builds_definition_usage_synonym_antonym():
    items = make_examples(row())
    assert {x["task"] for x in items} == {"definition", "usage", "synonym", "antonym"}
    assert all(x["training_eligible"] for x in items)
    usage = next(item for item in items if item["task"] == "usage")
    assert usage["prompt"] == "What source example illustrates the use of 'bright'?"
    assert usage["usage_example_kind"] == "sentence"


def test_usage_preserves_phrases_and_inflected_forms_without_false_claim():
    items = make_examples(row(example="brightly lit", word="bright"))
    usage = next(item for item in items if item["task"] == "usage")
    assert usage["response"] == "brightly lit"
    assert usage["usage_example_kind"] == "phrase_or_fragment"
    assert "Use the word" not in usage["prompt"]


def test_split_is_deterministic_and_casefolded():
    assert split_for_word("Bright") == split_for_word("bright")
    assert split_for_word("bright  light") == split_for_word("Bright Light")


def test_excludes_unapproved_sources_and_keeps_lemma_in_one_split(tmp_path):
    src, out = tmp_path / "input.jsonl", tmp_path / "out"
    rows = [
        row(),
        row(id="k", source="wiktionary_kaikki", license="CC-BY-SA-4.0; GFDL may also apply"),
        row(id="d", source="datamuse_api", training_eligible=False),
    ]
    src.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    report = generate_examples([src], out)
    assert report["unique_examples"] == 4
    assert report["rejections"]["source_not_allowlisted"] == 2
    splits = set()
    for name in ("train", "validation", "test"):
        for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            assert json.loads(line)["word"].casefold() == "bright"
            splits.add(name if line else "")
    assert len(splits) == 1


def test_requires_expected_attribution(tmp_path):
    src = tmp_path / "input.jsonl"
    src.write_text(json.dumps(row(attribution="wrong")) + "\n", encoding="utf-8")
    report = generate_examples([src], tmp_path / "out")
    assert report["unique_examples"] == 0
    assert report["rejections"]["unexpected_attribution"] == 1


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")


def test_evaluator_reports_metrics_coverage_and_unanswered(tmp_path):
    items = make_examples(row())
    test_items = [{**x, "split": "test"} for x in items[:2]]
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, test_items)
    _write_jsonl(pred, [{"example_id": test_items[0]["example_id"], "prediction": test_items[0]["response"]}])
    report = evaluate_predictions(gold, pred)
    assert report["status"] == "passed"
    assert report["evaluation_status"] == "incomplete"
    assert report["predictions"] == 1 and report["unanswered"] == 1
    assert report["coverage"] == 0.5
    assert report["exact_match"] == 1.0 and report["token_f1"] == 1.0


def test_evaluator_relation_scoring_ignores_answer_order(tmp_path):
    items = make_examples(row())
    synonym = next(x for x in items if x["task"] == "synonym")
    synonym = {**synonym, "split": "test"}
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, [synonym])
    _write_jsonl(pred, [{
        "example_id": synonym["example_id"],
        "prediction_terms": ["brilliant", "shining"],
    }])
    report = evaluate_predictions(gold, pred)
    assert report["exact_match"] == 1.0
    assert report["relation_metrics"]["set_exact_match"] == 1.0
    assert report["relation_metrics"]["precision"] == 1.0
    assert report["relation_metrics"]["recall"] == 1.0
    assert report["relation_metrics"]["f1"] == 1.0


def test_evaluator_relation_scoring_partial_predictions(tmp_path):
    items = make_examples(row())
    synonym = {**next(x for x in items if x["task"] == "synonym"), "split": "test"}
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, [synonym])
    _write_jsonl(pred, [{
        "example_id": synonym["example_id"],
        "prediction_terms": ["shining", "sparkling"],
    }])
    report = evaluate_predictions(gold, pred)
    assert report["relation_metrics"]["set_exact_match"] == 0.0
    assert report["relation_metrics"]["precision"] == 0.5
    assert report["relation_metrics"]["recall"] == 0.5
    assert report["relation_metrics"]["f1"] == 0.5


def test_evaluator_rejects_unknown_id(tmp_path):
    items = [{**make_examples(row())[0], "split": "test"}]
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, items)
    _write_jsonl(pred, [{"example_id": "unknown", "prediction": "x"}])
    with pytest.raises(ValueError, match="Unknown prediction ID"):
        evaluate_predictions(gold, pred)


def test_evaluator_rejects_duplicate_gold_ids(tmp_path):
    item = {**make_examples(row())[0], "split": "test"}
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, [item, item])
    _write_jsonl(pred, [])
    with pytest.raises(ValueError, match="Duplicate gold ID"):
        evaluate_predictions(gold, pred)


def test_evaluator_marks_zero_predictions_incomplete(tmp_path):
    item = {**make_examples(row())[0], "split": "test"}
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    _write_jsonl(gold, [item])
    _write_jsonl(pred, [])
    report = evaluate_predictions(gold, pred)
    assert report["evaluation_status"] == "incomplete"
    assert report["coverage"] == 0.0
    assert report["exact_match"] == 0.0


def test_normalization_and_f1():
    assert normalize("Bright, LIGHT!") == "bright light"
    assert token_f1("bright light", "Bright, light!") == 1.0
