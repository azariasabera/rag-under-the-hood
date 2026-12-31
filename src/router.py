"""
Decides where to search: in the handbook, in the slides, or in both.

How it works
The decision model reads only the question, not the documents. I describe what each source contains 
and give a few examples. It returns a probability for each route, and we take the highest.
If even the highest is low, the model is not sure. Then we search both, so we can't miss the right source.

To run: uv run --env-file .env python -m src.router "How long is parental leave?"
"""

import sys

from src.decision_llm import Decision, choose

SURE_ENOUGH = 0.7  # below this we search both

INSTRUCTIONS = """Where should we search for the answer to this question about the company GitLab?

Examples:
"Can I expense a new keyboard?" -> handbook
"Who do I tell when I lose my laptop?" -> handbook
"What was the gross margin last quarter?" -> slides
"Which customers does GitLab present as success stories?" -> slides
"How much revenue did GitLab make, and do employees get a bonus for it?" -> both"""

ROUTES = {
    "handbook": "How GitLab works inside. Rules and policies for employees, benefits, leave, expenses, hiring, "
                "security, incidents, releases, customer support.",
    "slides": "Presentations for investors, one per quarter. Revenue, growth, margins, cash flow, forecasts, "
              "share buybacks, customer numbers, customer stories, product strategy.",
    "both": "Only if the question needs facts from both, or if it could really be in either one.",
}


def choose_route(question: str) -> tuple[str, Decision]:
    """The route, and the full decision for its probabilities and tokens."""
    decision = choose(INSTRUCTIONS, ROUTES, f"Question: {question}")
    if decision.probabilities[decision.choice] < SURE_ENOUGH:
        return "both", decision
    return decision.choice, decision


if __name__ == "__main__":
    print(choose_route(sys.argv[1]))
