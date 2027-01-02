"""
Answers a question. Search then give the best sources to the LLM, get an answer with citations.

How it works
0. The router picks where to search: handbook, slides or both. With --route you pick it yourself.
1. Find the sources. Handbook: the 5 best chunks. Slides: the 5 best pages, as pictures.
   Both: 5 chunks and 3 pages, side by side. We never sort them together, their scores can't be compared.
2. Write the prompt: the rules, the sources with their ids, the question.
3. The LLM returns JSON. An answer is a list of claims, and every claim names its sources.

To retrieve slides I use the visual search (based on the PDF pages as images) instead of using the text extracted from
the slides.

To run: uv run --env-file .env python -m src.answer "How long is parental leave?"
        add --route handbook, slides or both to skip the router
"""

import argparse
import os
from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel

from src import colbert, llm, visual
from src.decision_llm import Decision
from src.load import SLIDES, load_chunks
from src.log import get_logger
from src.router import choose_route

logger = get_logger(__name__)

HOW_MANY = {"handbook": (5, 0), "slides": (0, 5), "both": (5, 3)}  # route: (chunks, pages)

PROMPT = """You answer questions about the company GitLab. Use only the sources below, not your own knowledge.

Rules:
- Split the answer into claims. A claim is one short sentence with one fact.
- Answer only what is asked. Leave out other facts, even if they are interesting.
- For every claim, give the ids of the sources that support it. Copy the ids exactly.
- If the sources do not contain the answer, set answerable to false and give no claims.

{sources}

Question: {question}"""


class Claim(BaseModel):
    text: str
    sources: list[str]  # chunk ids or "deck#page"


class Answer(BaseModel):
    answerable: bool
    claims: list[Claim]


@dataclass
class Result:
    answer: Answer
    retrieved: list[str]  # the ids we gave to the LLM
    reply: llm.Reply  # for the tokens and the time
    route: str
    routing: Decision | None  # what the router said, None if we picked the route ourselves


def draw_page(page_id: str) -> Image.Image:
    deck, number = page_id.split("#")
    return visual.draw_pages(SLIDES / f"{deck}.pdf", [int(number)])[page_id]


def write_prompt(question: str, chunks: dict[str, str], page_ids: list[str]) -> str:
    """chunks: from chunk id to its text. The pages themselves are sent as pictures."""
    sources = [f'<source id="{chunk_id}">\n{text}\n</source>' for chunk_id, text in chunks.items()]
    if page_ids:
        #sources.append("The pictures are slides. Their ids, in the same order: " + ", ".join(page_ids))
        sources.append('The pictures are slides. Each one is between <slide id="..."> and </slide>.')
    return PROMPT.format(sources="\n\n".join(sources), question=question)


def answer(question: str, route: str | None = None) -> Result:
    """route: handbook, slides or both. None: the router decides."""
    routing = None
    if route is None:
        # Previously we were talking just the argmax (.choice) but now a p(route) 
        # must have > 70% to be picked, else route="both"
        # decision = choose_route(question["question"])
        # route = decision.choice
        route, routing = choose_route(question)

    n_chunks, n_pages = HOW_MANY[route]
    chunk_ids = [hit.id for hit in colbert.search(question, n_chunks)] if n_chunks else []
    page_ids = [hit.id for hit in visual.search(question, n_pages)] if n_pages else []

    texts = {chunk.id: chunk.text for chunk in load_chunks()}
    prompt = write_prompt(question, {chunk_id: texts[chunk_id] for chunk_id in chunk_ids}, page_ids)
    #images = [draw_page(page_id) for page_id in page_ids] #see change in llm.ask() to send the images with their ids
    images = {page_id: draw_page(page_id) for page_id in page_ids}

    reply = llm.ask(os.environ["ANSWER_MODEL"], prompt, images, schema=Answer.model_json_schema())
    return Result(Answer.model_validate_json(reply.text), chunk_ids + page_ids, reply, route, routing)


def show(result: Result) -> None:
    logger.info("searched: %s", result.route)
    if result.routing:
        logger.info("router: %s, %d tokens in", result.routing.probabilities, result.routing.input_tokens)
    logger.info("answer: %d tokens in, %d tokens out", result.reply.input_tokens, result.reply.output_tokens)

    if not result.answer.answerable:
        print("Not in the documents.")
    for claim in result.answer.claims:
        print(f"- {claim.text}  [{', '.join(claim.sources)}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--route", choices=HOW_MANY, help="leave out to let the router decide")
    args = parser.parse_args()
    show(answer(args.question, args.route))
