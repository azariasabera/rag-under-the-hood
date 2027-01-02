"""
Sends a prompt to an LLM, with or without pictures, and saves the reply.

How it works
1. Did we send exactly this before? Then read the saved reply from data/cache/llm/.
2. Otherwise send it. If the free limit per minute is reached, wait and try again.
3. Save the reply. So a run that stops can continue later, and nothing is sent twice.

The key, the address and the model names are in .env
To run: uv run --env-file .env python -m src.llm
"""

import base64
import hashlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from openai import InternalServerError, OpenAI, RateLimitError
from PIL import Image

from src.log import get_logger

logger = get_logger(__name__)

REPLIES = Path("data/cache/llm")
TRIES = 5
WAIT = 30  # seconds before we try again


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float  # how long the LLM took, without our waiting


@cache
def load_client() -> OpenAI:
    # max_retries=0: we do the waiting ourselves, so we can see it in the log
    return OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], max_retries=0, timeout=120)


def to_base64(image: Image.Image) -> str:
    """A picture has to be sent as text, base64 does that."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def image_part(image: Image.Image) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{to_base64(image)}"}}


def remove_thoughts(text: str | None) -> str:
    """Gemma writes its thinking in front of the answer: <thought>...</thought>answer"""
    return re.sub(r"<thought>.*?</thought>", "", text or "", flags=re.DOTALL).strip()


def send(model: str, messages: list[dict], options: dict) -> Reply:
    """Send it, and wait when we are too fast or the server is busy."""
    for attempt in range(1, TRIES + 1):
        try:
            start = time.perf_counter()
            response = load_client().chat.completions.create(model=model, messages=messages, **options)
            seconds = time.perf_counter() - start
            usage = response.usage
            text = remove_thoughts(response.choices[0].message.content)
            return Reply(text, usage.prompt_tokens, usage.completion_tokens, round(seconds, 2))
        except (RateLimitError, InternalServerError) as error:
            # Waiting doesn't help when the limit per day is reached
            if "PerDay" in str(error) or attempt == TRIES:
                raise
            logger.info("%s, waiting %d seconds (try %d of %d)", type(error).__name__, WAIT, attempt, TRIES)
            time.sleep(WAIT)


def reply_path(model: str, messages: list[dict], options: dict) -> Path:
    """The file where the reply to this exact request is saved, for example data/cache/llm/a9891e52282f....json
    The same request always gives the same name. Another model, word or picture gives another name.
    """
    request = json.dumps([model, messages, options]).encode()  # sha256 needs bytes
    # The request converted into a unique hash, returned as a sequence of hexadecimal characters 0-9,a-f
    fingerprint = hashlib.sha256(request).hexdigest()  # e.g. a9891e52282f... 64 characters
    return REPLIES / f"{fingerprint}.json"


def ask(model: str, prompt: str, images: dict[str, Image.Image] | None = None, schema: dict | None = None) -> Reply:
    """The reply to this prompt, from the saved ones if we asked it before.
    images: from id to picture. Each picture is sent between <slide id=...> and </slide>.
    schema: if given, the reply is JSON with these fields."""
    # One message with the text first, then the pictures:
    # {"role": "user", "content": [
    #     {"type": "text", "text": "How long is ..."},
    #     {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}},
    # ]}
    #content = [{"type": "text", "text": prompt}] + [image_part(image) for image in images]
    #messages = [{"role": "user", "content": content}]
    """
    One issue with the above is the LLM might struggle to correcly associate the image ids found in prompt
    with the actual images. So we send the text first, then for each image we send its id and the image itself.
    {"role": "user", "content": [
            {"type": "text", "text": "How long is ..."},
            {"type": "text", "text": "<slide id='123'>"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}},
            {"type": "text", "text": "</slide>"},
            {"type": "text", "text": "<slide id='456'>"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}},
            {"type": "text", "text": "</slide>"},
        ]}
    This helps the LLM better map id to image, but ofcourse adds more tokens to the content.
    <slide> and </slide> are added bc I noticed the LLM gets confused if the id comes right 
    before the image or after and sometimes mixes in citation.
    """
    content = [{"type": "text", "text": prompt}]
    for image_id, image in (images or {}).items():
        content.append({"type": "text", "text": f'<slide id="{image_id}">'})
        content.append(image_part(image))
        content.append({"type": "text", "text": "</slide>"})
    messages = [{"role": "user", "content": content}]

    options = {}
    if schema:
        options["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}

    path = reply_path(model, messages, options)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return Reply(**saved)  # ** passes the saved fields by name: text=..., input_tokens=...

    reply = send(model, messages, options)
    if not reply.text:
        raise ValueError(f"{model} sent an empty reply")  # don't save it, so we can ask again

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(reply), indent=2, ensure_ascii=False), encoding="utf-8")
    return reply


if __name__ == "__main__":
    print(ask(os.environ["ANSWER_MODEL"], "What is RAG in AI? Answer in one sentence."))
