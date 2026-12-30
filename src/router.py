"""
Decides where to search: in the handbook, in the slides, or in both.

How it works
One small LLM call reads only the question, not the documents. The prompt says what each source contains
and shows a few examples. The LLM returns one word: handbook, slides or both.

To run: uv run --env-file .env python -m src.router "How long is parental leave?"
"""

import os
import sys
from typing import Literal

from pydantic import BaseModel

from src import llm

PROMPT = """Decide where to search for the answer to a question about the company GitLab.

handbook: how GitLab works inside. Rules and policies for employees, benefits, leave, expenses, hiring, security,
incidents, releases, customer support.
slides: presentations for investors, one per quarter. Revenue, growth, margins, cash flow, forecasts, share buybacks,
customer numbers, customer stories, product strategy.
both: only if the question needs facts from both, or if it could really be in either one.

Examples:
"Can I expense a new keyboard?" -> handbook
"Who do I tell when I lose my laptop?" -> handbook
"What was the gross margin last quarter?" -> slides
"Which customers does GitLab present as success stories?" -> slides
"How much revenue did GitLab make, and do employees get a bonus for it?" -> both

Question: {question}"""


class Choice(BaseModel):
    route: Literal["handbook", "slides", "both"]  # the LLM can only pick one of these


def choose_route(question: str) -> tuple[str, llm.Reply]:
    """The route, and the full reply for its tokens and time."""
    reply = llm.ask(os.environ["ANSWER_MODEL"], PROMPT.format(question=question), schema=Choice.model_json_schema())
    return Choice.model_validate_json(reply.text).route, reply


if __name__ == "__main__":
    print(choose_route(sys.argv[1]))
