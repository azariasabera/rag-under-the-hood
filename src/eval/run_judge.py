"""
Compares the judge with my own labels, to see if we can trust the judge. It makes no LLM calls.

    uv run python -m src.eval.run_judge  (40 dev answers, I improved the judge's rule with these)
    uv run python -m src.eval.run_judge --split test  (20 fresh answers, the rule didn't change after these)

It needs the answers of run_answers.py for the same split.
"""

import argparse
import csv
import json
from pathlib import Path

from src.eval.metrics import cohens_kappa
from src.eval.run import RESULTS

LABELS = {"dev": Path("eval/human_labels.csv"), "test": Path("eval/human_labels_test.csv")}

JUDGEMENT_THRESHOLD = 0.5 # claim is correct/supported if > the threshold


def judge_labels(row: dict) -> dict[str, bool]:
    """The judge's verdicts on one answer, in the same form as my labels. row: from the results file."""
    citations = [claim["supported"] for claim in row["claims"]]
    return {
        "correct": row["correct"] >= JUDGEMENT_THRESHOLD,
        # Supported means: every claim has at least one source that supports it
        "supported": all(any(p >= JUDGEMENT_THRESHOLD for p in claim) for claim in citations),
    }


def compare(labels: list[dict], rows: dict[str, dict], column: str) -> dict:
    """column: correct or supported. Answers I left empty are skipped."""
    ids = [label["id"] for label in labels if label[column] != ""]
    mine = [label[column] == "1" for label in labels if label[column] != ""]
    judge = [judge_labels(rows[question_id])[column] for question_id in ids]
    different = [question_id for question_id, a, b in zip(ids, mine, judge) if a != b]
    return {
        "answers": len(ids),
        "i_said_true": sum(mine),
        "judge_said_true": sum(judge),
        "agreement": round(1 - len(different) / len(ids), 3),
        "kappa": round(cohens_kappa(mine, judge), 3),
        "different": different,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=LABELS, default="dev")
    split = parser.parse_args().split

    with LABELS[split].open(encoding="utf-8", newline="") as file:
        labels = list(csv.DictReader(file))
    results = json.loads((RESULTS / f"answers_router_{split}.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in results["questions"]}

    scores = {column: compare(labels, rows, column) for column in ["correct", "supported"]}
    (RESULTS / f"kappa_{split}.json").write_text(json.dumps(scores, indent=2))
    for column, score in scores.items():
        print(column, score)
