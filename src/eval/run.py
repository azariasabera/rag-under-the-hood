"""
Runs the questions through one search method and saves the scores.
Methods that start with "slides_" get the slide questions, all others the handbook questions.

    uv run python -m src.eval.run --method hybrid  (dev questions)
    uv run python -m src.eval.run --method hybrid --split test (only for final numbers)
"""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

from src import bm25, colbert, cross_encoder, hybrid, semantic, slide_text, visual, weaviate_store
from src.eval.metrics import recall_at_k, reciprocal_rank
from src.load import load_chunks
from src.log import get_logger

logger = get_logger(__name__)

METHODS = {
    "bm25": bm25.search,
    "semantic": semantic.search,
    "colbert": colbert.search,
    "hybrid": hybrid.search,
    "hybrid_colbert": colbert.rerank_hybrid,  # hybrid, then ColBERT
    "hybrid_cross": cross_encoder.search,  # hybrid, then the cross-encoder
    "weaviate_ranked": weaviate_store.search_ranked,
    "weaviate_relative": weaviate_store.search_relative,
    "slides_bm25": slide_text.search_bm25,  # these four search the text of the PDF pages
    "slides_semantic": slide_text.search_semantic,
    "slides_hybrid": slide_text.search_hybrid,
    "slides_colbert": slide_text.search_colbert,
    "slides_image": partial(visual.search, boost_quarter=False),  # the pages as pictures
    "slides_image_quarter": visual.search,  # the same, but the decks of the quarter in the question get a boost
}
HANDBOOK_TYPES = ["exact", "paraphrase", "multi"]  # the handbook questions that have an answer
SLIDE_TYPES = ["slide_text", "slide_visual"]
QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("results")
DEPTH = 20  # how many results we ask for. RR looks at all of them, recall at the first 5

def load_questions(split: str, types: list[str]) -> list[dict]:
    """The questions of these types, from one split: dev or test."""
    questions = []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        if question["split"] == split and question["type"] in types:
            questions.append(question)
    return questions


def load_sections(types: list[str]) -> dict[str, tuple[str, str]]:
    """From the id of a search result to its section. For slides that is (deck, page number)."""
    if types == SLIDE_TYPES:
        return {page_id: tuple(page_id.split("#")) for page_id in slide_text.load_pages()}
    return {chunk.id: (chunk.doc, chunk.section) for chunk in load_chunks()}


def evaluate(search, questions: list[dict], section_of: dict[str, tuple[str, str]]) -> list[dict]:
    """Search for every question and score the results. Returns one row per question."""
    search(questions[0]["question"], DEPTH)  # the first search loads the model, don't count that time

    rows = []
    for question in questions:
        start = time.perf_counter()
        hits = search(question["question"], DEPTH)
        milliseconds = (time.perf_counter() - start) * 1000

        found = [section_of[hit.id] for hit in hits]
        relevant = {(r["doc"], r["section"]) for r in question["relevant"]}
        rows.append({
            "id": question["id"],
            "type": question["type"],
            "recall@5": recall_at_k(found, relevant, 5),
            "rr": reciprocal_rank(found, relevant),
            "ms": round(milliseconds, 1),
            "top5": [hit.id for hit in hits[:5]],
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    """The averages over some rows."""
    return {
        "questions": len(rows),
        "recall@5": round(statistics.mean(row["recall@5"] for row in rows), 3),
        "mrr": round(statistics.mean(row["rr"] for row in rows), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    types = SLIDE_TYPES if args.method.startswith("slides_") else HANDBOOK_TYPES
    rows = evaluate(METHODS[args.method], load_questions(args.split, types), load_sections(types))

    summary = {"all": summarize(rows)}
    for question_type in types:
        summary[question_type] = summarize([row for row in rows if row["type"] == question_type])

    median_ms = statistics.median(row["ms"] for row in rows)
    result = {"method": args.method, "split": args.split, "median_ms": median_ms, "summary": summary, "questions": rows}

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.method}_{args.split}.json"
    path.write_text(json.dumps(result, indent=2))
    logger.info("saved %s", path)

    print(f"{args.method} on {args.split}, {median_ms:.0f} ms per question")
    for name, numbers in summary.items():
        print(f"{name:<12} {numbers['questions']:>3} questions   recall@5 {numbers['recall@5']:.3f}   MRR {numbers['mrr']:.3f}")
