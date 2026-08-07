from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path


PUNCT = set(string.punctuation)


def norm(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(" " if char in PUNCT else char for char in text)
    return re.sub(r"\s+", " ", text).strip()


def yesno(text: str) -> str:
    normalized = norm(text)
    if normalized.startswith("yes"):
        return "yes"
    if normalized.startswith("no"):
        return "no"
    if " yes " in f" {normalized} ":
        return "yes"
    if " no " in f" {normalized} ":
        return "no"
    return normalized.split()[0] if normalized.split() else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--result-file", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    questions = [json.loads(line) for line in Path(args.question_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = {}
    for line in Path(args.result_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        predictions[str(row["question_id"])] = row.get("text", "")

    tp = fp = tn = fn = other = 0
    category_counts = {}
    category_correct = {}
    for question in questions:
        qid = str(question["question_id"])
        if qid not in predictions:
            other += 1
            continue
        pred = yesno(predictions[qid])
        gold = yesno(question.get("answer", ""))
        category = str(question.get("category", "all"))
        category_counts[category] = category_counts.get(category, 0) + 1
        if pred == gold:
            category_correct[category] = category_correct.get(category, 0) + 1
        if pred not in {"yes", "no"}:
            other += 1
        elif pred == "yes" and gold == "yes":
            tp += 1
        elif pred == "yes" and gold == "no":
            fp += 1
        elif pred == "no" and gold == "no":
            tn += 1
        elif pred == "no" and gold == "yes":
            fn += 1

    total = tp + fp + tn + fn + other
    answered = tp + fp + tn + fn
    accuracy = (tp + tn) / total * 100.0 if total else 0.0
    precision = tp / (tp + fp) * 100.0 if tp + fp else 0.0
    recall = tp / (tp + fn) * 100.0 if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    payload = {
        "bench": "pope",
        "total": total,
        "answered_yesno": answered,
        "other_or_missing": other,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "category_accuracy": {
            category: category_correct.get(category, 0) / count * 100.0
            for category, count in category_counts.items()
        },
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
