"""Score supplied model predictions against the held-out lexical test split."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.casefold()))


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def normalize_relation_terms(terms: list[str]) -> set[str]:
    return {normalize(term) for term in terms if normalize(term)}


def parse_relation_prediction(value: str) -> list[str]:
    """Parse simple delimited output; use prediction_terms for comma-bearing terms."""
    return [part.strip() for part in re.split(r"[,;\n]+", value) if part.strip()]


def relation_scores(predicted: set[str], expected: set[str]) -> tuple[bool, float, float, float]:
    if not expected:
        raise ValueError("Gold relation_terms must contain at least one term")
    overlap = len(predicted & expected)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return predicted == expected, precision, recall, f1


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path}:{line_no}")
            rows.append(row)
    return rows


def evaluate_predictions(gold_path: Path, predictions_path: Path) -> dict[str, Any]:
    gold: dict[str, dict[str, Any]] = {}
    for line_no, row in enumerate(_read_jsonl(gold_path), 1):
        if row.get("split") != "test":
            raise ValueError(f"Gold row {line_no} is not from the test split")
        key = row.get("example_id")
        if not isinstance(key, str) or not key:
            raise TypeError(f"Gold row {line_no} has an invalid example_id")
        if key in gold:
            raise ValueError(f"Duplicate gold ID: {key}")
        if not isinstance(row.get("response"), str):
            raise TypeError(f"Gold row {line_no} has an invalid response")
        if not isinstance(row.get("task"), str):
            raise TypeError(f"Gold row {line_no} has an invalid task")
        if row["task"] in {"synonym", "antonym"}:
            terms = row.get("relation_terms")
            if not isinstance(terms, list) or not all(isinstance(x, str) for x in terms):
                raise TypeError(f"Gold relation row {line_no} has invalid relation_terms")
            if not normalize_relation_terms(terms):
                raise ValueError(f"Gold relation row {line_no} has no usable relation_terms")
        gold[key] = row

    predictions: dict[str, dict[str, Any]] = {}
    for line_no, row in enumerate(_read_jsonl(predictions_path), 1):
        key = row.get("example_id")
        if not isinstance(key, str) or not key:
            raise TypeError(f"Invalid prediction ID at line {line_no}")
        has_text = isinstance(row.get("prediction"), str)
        has_terms = isinstance(row.get("prediction_terms"), list)
        if not has_text and not has_terms:
            raise TypeError(f"Prediction row {line_no} needs prediction text or prediction_terms")
        if gold[key]["task"] not in {"synonym", "antonym"} and not has_text:
            raise TypeError(f"Non-relation prediction row {line_no} requires prediction text")
        if has_terms and not all(isinstance(x, str) for x in row["prediction_terms"]):
            raise TypeError(f"prediction_terms must contain only strings at line {line_no}")
        if key in predictions:
            raise ValueError(f"Duplicate prediction ID: {key}")
        if key not in gold:
            raise ValueError(f"Unknown prediction ID: {key}")
        predictions[key] = row

    by_task: dict[str, list[dict[str, float]]] = defaultdict(list)
    exact, total_f1 = 0, 0.0
    relation_rows: list[tuple[bool, float, float, float]] = []
    for key, prediction_row in predictions.items():
        gold_row = gold[key]
        task = gold_row["task"]
        prediction_text = prediction_row.get("prediction")
        if task in {"synonym", "antonym"}:
            if "prediction_terms" in prediction_row:
                predicted_terms = prediction_row["prediction_terms"]
            else:
                predicted_terms = parse_relation_prediction(prediction_text)
            expected_set = normalize_relation_terms(gold_row["relation_terms"])
            predicted_set = normalize_relation_terms(predicted_terms)
            rel_exact, precision, recall, rel_f1 = relation_scores(predicted_set, expected_set)
            relation_rows.append((rel_exact, precision, recall, rel_f1))
            match = rel_exact
            if prediction_text is None:
                prediction_text = ", ".join(predicted_terms)
        else:
            match = normalize(prediction_text) == normalize(gold_row["response"])
        score = token_f1(prediction_text, gold_row["response"])
        exact += int(match)
        total_f1 += score
        metrics = {"exact": float(match), "token_f1": score}
        if task in {"synonym", "antonym"}:
            metrics.update({
                "relation_exact": float(rel_exact),
                "relation_precision": precision,
                "relation_recall": recall,
                "relation_f1": rel_f1,
            })
        by_task[task].append(metrics)

    total = len(predictions)
    gold_total = len(gold)
    unanswered = gold_total - total

    def mean(items: list[dict[str, float]], key: str) -> float:
        return sum(item[key] for item in items) / len(items) if items else 0.0

    per_task = {}
    for task, items in sorted(by_task.items()):
        metrics = {
            "count": len(items),
            "exact_match": mean(items, "exact"),
            "token_f1": mean(items, "token_f1"),
        }
        if task in {"synonym", "antonym"}:
            metrics.update({
                "relation_set_exact_match": mean(items, "relation_exact"),
                "relation_precision": mean(items, "relation_precision"),
                "relation_recall": mean(items, "relation_recall"),
                "relation_f1": mean(items, "relation_f1"),
            })
        per_task[task] = metrics

    relation_report = None
    if relation_rows:
        relation_report = {
            "count": len(relation_rows),
            "set_exact_match": sum(x[0] for x in relation_rows) / len(relation_rows),
            "precision": sum(x[1] for x in relation_rows) / len(relation_rows),
            "recall": sum(x[2] for x in relation_rows) / len(relation_rows),
            "f1": sum(x[3] for x in relation_rows) / len(relation_rows),
        }

    return {
        # "passed" means the files are structurally valid, not that the model
        # achieved an acceptable score. See evaluation_status and metrics.
        "status": "passed",
        "evaluation_status": "complete" if unanswered == 0 else "incomplete",
        "gold_examples": gold_total,
        "predictions": total,
        "unanswered": unanswered,
        "coverage": total / gold_total if gold_total else 0.0,
        "exact_match": exact / total if total else 0.0,
        "token_f1": total_f1 / total if total else 0.0,
        "relation_metrics": relation_report,
        "per_task": per_task,
        "relation_prediction_format_note": (
            "For unambiguous relation scoring, provide prediction_terms as a JSON string array. "
            "Delimited prediction text is supported as a fallback, but terms containing commas "
            "cannot be parsed unambiguously from plain text."
        ),
        "note": (
            "Metrics cover supplied predictions only; unanswered gold items are excluded "
            "from exact-match and token-F1 denominators. Structural status does not indicate "
            "model quality. Always report coverage and per-task metrics."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/lexical_examples_cc_by_4.0/test.jsonl"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/language-knowledge/lexical_evaluation.json"))
    args = parser.parse_args()
    report = evaluate_predictions(args.gold, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
