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

def evaluate_predictions(gold_path: Path, predictions_path: Path) -> dict[str, Any]:
    gold = {}
    with gold_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "test":
                raise ValueError("Gold file contains a non-test example")
            gold[row["example_id"]] = row
    predictions = {}
    with predictions_path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("example_id"), str) or not isinstance(row.get("prediction"), str):
                raise TypeError(f"Invalid prediction row at line {line_no}")
            key = row["example_id"]
            if key in predictions:
                raise ValueError(f"Duplicate prediction ID: {key}")
            if key not in gold:
                raise ValueError(f"Unknown prediction ID: {key}")
            predictions[key] = row["prediction"]
    by_task, exact, total_f1 = defaultdict(list), 0, 0.0
    for key, prediction in predictions.items():
        reference = gold[key]["response"]
        match, score = normalize(prediction) == normalize(reference), token_f1(prediction, reference)
        exact += int(match)
        total_f1 += score
        by_task[gold[key]["task"]].append((match, score))
    total = len(predictions)
    return {
        "status": "passed", "gold_examples": len(gold), "predictions": total,
        "unanswered": len(gold) - total, "exact_match": exact / total if total else 0.0,
        "token_f1": total_f1 / total if total else 0.0,
        "per_task": {task: {"count": len(items),
            "exact_match": sum(x[0] for x in items) / len(items),
            "token_f1": sum(x[1] for x in items) / len(items)}
            for task, items in sorted(by_task.items())},
        "note": "Metrics cover supplied predictions only; unanswered gold items are reported separately.",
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
