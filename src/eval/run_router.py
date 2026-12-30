"""
Checks if the router picks the right source, and saves the result.
We know the right source from the question type. Unanswerable questions have no right source, so we skip them.

    uv run --env-file .env python -m src.eval.run_router  (dev questions)
    uv run --env-file .env python -m src.eval.run_router --split test (only for final numbers)
"""

import argparse
import json
import statistics

from src.eval.run import HANDBOOK_TYPES, RESULTS, SLIDE_TYPES, load_questions
from src.router import choose_route


def summarize(rows: list[dict]) -> dict:
    return {
        "questions": len(rows),
        "exact": sum(row["route"] == row["expected"] for row in rows),
        "found": sum(row["route"] in (row["expected"], "both") for row in rows),  # "both" also searches the right one
        "mean_input_tokens": round(statistics.mean(row["input_tokens"] for row in rows)),
        "mean_output_tokens": round(statistics.mean(row["output_tokens"] for row in rows)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split

    rows = []
    for question in load_questions(split, HANDBOOK_TYPES + SLIDE_TYPES):
        route, reply = choose_route(question["question"])
        expected = "slides" if question["type"] in SLIDE_TYPES else "handbook"
        rows.append({"id": question["id"], "expected": expected, "route": route,
                     "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens})
        if route != expected:
            print(f"{question['id']}: expected {expected}, got {route}: {question['question']}")

    summary = summarize(rows)
    path = RESULTS / f"router_{split}.json"
    path.write_text(json.dumps({"split": split, "summary": summary, "questions": rows}, indent=2))
    print(summary)
