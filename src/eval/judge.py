"""
Checks the answers of the LLM. The judge is a decision model, so it is not the model that wrote the answer.

It checks two things
1. Citations: does this source support this claim? It sees one claim and one source, a text or a slide picture.
2. Correctness: does the answer say the same as my reference answer? It doesn't see the sources.

Every result is a probability: 0.97 means 97% sure that it is right. From 0.5 we count it as True.
I keep the probabilities, so I can look up the cases where the judge was not sure.

Some things we know without asking
- A source we never gave to the LLM is made up, so it doesn't support anything.
- Unanswerable questions are correct if the LLM says it can't find the answer. For all others that is wrong.

To run, with one or more question ids: uv run --env-file .env python -m src.eval.judge q003 q118
"""

import json
import sys

from src.answer import Answer, Result, answer, draw_page, show
from src.decision_llm import yes_or_no
from src.eval.run import QUESTIONS
from src.load import load_chunks

CITATION_RULES = """Does the source support the claim? The claim is part of an answer to the question.

Say yes only if the source itself states the claim, or if it clearly follows from the source.
Say no if a part of the claim is missing or different, even if you know that the claim is true."""

CORRECT_RULES = """Does the LLM's answer correctly answer the question? Use the reference answer to check the facts.

Say yes if everything the question asks for is answered and nothing contradicts the reference.
The reference answer may contain more than the question asks for. A missing exception or extra detail is fine,
unless most people would then do the wrong thing. Other words and extra facts are fine too.
Say no if a part of the question is not answered, or if a fact is wrong, for example another number, date or name."""


def check_citation(question: str, claim: str, source_id: str, texts: dict[str, str]) -> float:
    """How sure is the judge that this source supports this claim?
    texts: from chunk id to its text. An id that isn't in there is a slide."""
    if source_id in texts:
        source, images = texts[source_id], []
    else:
        source, images = "the slide in the picture", [draw_page(source_id)]
    text = f"Question: {question}\nClaim: {claim}\nSource: {source}"
    return yes_or_no(CITATION_RULES, text, images).probabilities["yes"]


def check_citations(question: str, result: Result) -> list[list[float]]:
    """For each claim, a probability for each of its sources."""
    texts = {chunk.id: chunk.text for chunk in load_chunks()}
    checked = []
    for claim in result.answer.claims:
        probabilities = []
        for source_id in claim.sources:
            if source_id in result.retrieved:
                probabilities.append(check_citation(question, claim.text, source_id, texts))
            else:
                probabilities.append(0.0)  # the LLM made this source up
        checked.append(probabilities)
    return checked


def check_answer(question: dict, llm_answer: Answer) -> float:
    """How sure is the judge that the answer is correct?
    question: one line of questions.jsonl, with my reference answer."""
    if question["type"] == "unanswerable":
        return 0.0 if llm_answer.answerable else 1.0
    # The question has an answer, but the LLM says it can't find it
    if not llm_answer.answerable:
        return 0.0
    claims = " ".join(claim.text for claim in llm_answer.claims)
    text = f"Question: {question['question']}\nReference answer: {question['answer']}\nLLM's answer: {claims}"
    return yes_or_no(CORRECT_RULES, text).probabilities["yes"]


def to_verdicts(checked: list[list[float]]) -> list[list[bool]]:
    """From probabilities to True or False. This is what citations.py needs."""
    return [[probability >= 0.5 for probability in claim] for claim in checked]


if __name__ == "__main__":
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        if question["id"] in sys.argv[1:]:
            print(f"\n{question['id']}: {question['question']}\nreference: {question['answer']}")
            result = answer(question["question"])
            show(result)
            print("citations:", check_citations(question["question"], result))
            print("correct:", check_answer(question, result.answer))
