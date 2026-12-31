"""
Asks a decision model to pick an answer. 
This implementation is separae from llm.py because the model doesn't write text, 
it gives a probability for each possible answer.

I use it for two jobs
- the router: search in the handbook, the slides or both?  -> choose()
- the judge: does this source support this claim, yes or no?  -> yes_or_no()

I'm using such model because it is made for such questions, it says how sure it is, 
plus its free limits are much higher (Gemini API). But it can't explain its choice.

The OpenAI client can't talk to it, so I send the request myself with httpx.
Replies are saved in the same folder as in llm.py, so nothing is sent twice.
Docs: https://aistudio.google.com/docs/decisions-api

To run: uv run --env-file .env python -m src.decision_llm
"""

import json
import os
import time
from dataclasses import asdict, dataclass

import httpx
from PIL import Image

from src.llm import TRIES, WAIT, reply_path, to_base64
from src.log import get_logger

logger = get_logger(__name__)

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


@dataclass
class Decision:
    probabilities: dict[str, float]  # e.g. {"handbook": 0.98, "slides": 0.01, "both": 0.01}
    input_tokens: int  # there are no output tokens!
    seconds: float

    @property # so it can be accessed as attribute with .choice 
    def choice(self) -> str:
        """The answer with the highest probability."""
        return max(self.probabilities, key=self.probabilities.get)


def send(body: dict) -> dict:
    """Send it, and wait when we are too fast or the server is busy. Adds how many seconds it took."""
    for attempt in range(1, TRIES + 1):
        start = time.perf_counter()
        response = httpx.post(URL, json=body, headers={"x-goog-api-key": os.environ["LLM_API_KEY"]}, timeout=60)
        seconds = time.perf_counter() - start
        if response.is_success:
            return response.json() | {"seconds": round(seconds, 2)}

        # 429: too many requests. 500 and higher: a problem at Google. Anything else is our own
        can_wait = response.status_code == 429 or response.status_code >= 500
        if not can_wait or "PerDay" in response.text or attempt == TRIES:
            raise RuntimeError(f"decision model, error {response.status_code}: {response.text}")
        logger.info("error %d, waiting %d seconds (try %d of %d)", response.status_code, WAIT, attempt, TRIES)
        time.sleep(WAIT)


def ask(text: str, images: list[Image.Image], question: dict) -> Decision:
    """The decision, from the saved ones if we asked it before."""
    content = [{"type": "text", "text": text}]
    # image part is different than in openai client
    for image in images:
        content.append({"type": "image", "mime_type": "image/png", "data": to_base64(image)})

    model = os.environ["DECISION_MODEL"]
    path = reply_path(model, content, question)
    if path.exists():
        return Decision(**json.loads(path.read_text(encoding="utf-8")))

    # One request can hold many questions, each with a name. We send one and call it "q"
    reply = send({"model": model, "input": content, "questions": {"q": question}})
    answer = reply["answers"]["q"]

    # If Router is asking, 
    # e.g. answer = {"choice": "both", "probabilities": {"handbook": 0.08, "slides": 0.01, "both": 0.91}}
    if question["type"] == "choice":
        probabilities = answer["probabilities"]
    # If Judge is asking
    # e.g. answer = {"noul": 0.97}
    else:
        probabilities = {"yes": answer["noul"], "no": 1 - answer["noul"]}  # noul is what Google calls yes/no
    decision = Decision(probabilities, reply["usage"]["total_input_tokens"], reply["seconds"])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(decision), indent=2), encoding="utf-8")
    return decision


def yes_or_no(instructions: str, text: str, images: list[Image.Image] = []) -> Decision:
    """instructions: the rules, and when to say yes.
    text: what to judge. For an answer: the question, my answer and the LLM's answer.
          For a citation: the question, the claim and the source.
    images: only for a citation from a slide."""
    return ask(text, images, {"type": "noul", "instructions": instructions})


def choose(instructions: str, options: dict[str, str], text: str) -> Decision:
    """options: from the name of each option to when it is the right one."""
    # no images in user questions so that part is empty list
    return ask(text, [], {"type": "choice", "instructions": instructions, "criteria": options})


if __name__ == "__main__":
    print(yes_or_no("Is this about food?", "Pizza with extra cheese"))
    print(choose("What is it?", {"fruit": "grows on a plant", "animal": "a living creature"}, "a banana"))
