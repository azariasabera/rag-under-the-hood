"""
Answers the questions, lets the judge check the answers, and saves the scores.

    uv run --env-file .env python -m src.eval.run_answers  (dev questions)
    uv run --env-file .env python -m src.eval.run_answers --split test (only for final numbers)
    
we can add --route both to skip the router and always search both

All replies are saved, so if it stops, run it again and it continues.
"""

import argparse
import json
import statistics

from src.answer import HOW_MANY, answer
from src.eval.citations import citation_coverage, citation_precision
from src.eval.judge import check_answer, check_citations, to_verdicts
from src.eval.run import HANDBOOK_TYPES, RESULTS, SLIDE_TYPES, load_questions, load_sections

TYPES = HANDBOOK_TYPES + SLIDE_TYPES + ["unanswerable"]


def found_everything(question: dict, retrieved: list[str]) -> bool:
    """Did search give the LLM all the sections it needs? If not, a wrong answer is not only the LLM's fault."""
    section_of = load_sections(HANDBOOK_TYPES) | load_sections(SLIDE_TYPES)
    found = {section_of[source_id] for source_id in retrieved}
    relevant = {(r["doc"], r["section"]) for r in question["relevant"]}
    return relevant <= found  # <= means: all of these are also in the other set


def run_question(question: dict, route: str | None) -> dict:
    """Answer one question and judge it. Returns one row for the results file."""
    result = answer(question["question"], route)
    checked = check_citations(question["question"], result)
    claims = []
    for claim, probabilities in zip(result.answer.claims, checked):
        claims.append({"text": claim.text, "sources": claim.sources, "supported": probabilities})

    # The router is a second request. Without it there is only the answer
    calls = [result.reply] + ([result.routing] if result.routing else [])
    return {
        "id": question["id"],
        "type": question["type"],
        "route": result.route,
        "retrieved": result.retrieved,
        "found_everything": found_everything(question, result.retrieved),
        "answerable": result.answer.answerable,
        "claims": claims,
        "correct": check_answer(question, result.answer),
        "requests": len(calls),
        "input_tokens": sum(call.input_tokens for call in calls),
        "output_tokens": result.reply.output_tokens,
        "llm_seconds": round(sum(call.seconds for call in calls), 2),
    }


def summarize(rows: list[dict]) -> dict:
    """The scores over some rows. The judge itself is not in the tokens and the time."""
    verdicts = to_verdicts([claim["supported"] for row in rows for claim in row["claims"]])
    return {
        "questions": len(rows),
        "correct": sum(row["correct"] >= 0.5 for row in rows),
        "refused": sum(not row["answerable"] for row in rows),
        "found_everything": sum(row["found_everything"] for row in rows),
        "found_and_correct": sum(row["found_everything"] and row["correct"] >= 0.5 for row in rows),
        "claims": len(verdicts),
        "citation_precision": round(citation_precision(verdicts), 3) if verdicts else None,  # None: nothing to score
        "citation_coverage": round(citation_coverage(verdicts), 3) if verdicts else None,
        "requests": statistics.mean(row["requests"] for row in rows),
        "input_tokens": round(statistics.mean(row["input_tokens"] for row in rows)),
        "output_tokens": round(statistics.mean(row["output_tokens"] for row in rows)),
        "llm_seconds": round(statistics.median(row["llm_seconds"] for row in rows), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--route", choices=HOW_MANY, help="leave out to let the router decide")
    args = parser.parse_args()

    rows = [run_question(question, args.route) for question in load_questions(args.split, TYPES)]
    # Unanswerable questions need no source, so "found_everything" says nothing there
    summary = {"all": summarize(rows), "has an answer": summarize([r for r in rows if r["type"] != "unanswerable"])}
    for question_type in TYPES:
        summary[question_type] = summarize([row for row in rows if row["type"] == question_type])

    path = RESULTS / f"answers_{args.route or 'router'}_{args.split}.json"
    path.write_text(json.dumps({"split": args.split, "summary": summary, "questions": rows}, indent=2, ensure_ascii=False))
    for name, scores in summary.items():
        print(name, scores)
    print("saved", path)
