"""
Gets the handbook pages ready: download what's missing, clean, chunk.

Run it with: uv run python -m src.load
It prints how many chunks we have, how long they are, and 5 random ones to read.
"""

import random
import re
import statistics
from urllib.request import urlopen
from pathlib import Path

import yaml
from functools import cache

from src.chunk import chunk_page, count_tokens
from src.log import get_logger
from src.types import Chunk

logger = get_logger(__name__)

SOURCES = Path("data/sources.yaml")
HANDBOOK = Path("data/raw/handbook")
SLIDES = Path("data/raw/slides")
REPO = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw"


def download_missing(sources: dict) -> None:
    """Fetch files we don't have yet. The commit pins the handbook version."""
    commit = sources["handbook"]["commit"]
    files = {HANDBOOK / p: f"{REPO}/{commit}/content/handbook/{p}" for p in sources["handbook"]["pages"]}
    files |= {SLIDES / f"{d['name']}.pdf": d["url"] for d in sources["slides"]["decks"]}
    for path, url in files.items():
        if not path.exists():
            logger.info("downloading %s", path)
            with urlopen(url, timeout=60) as response:
                content = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content) # write binary works for both text and PDF
            # or
            # with open(path, "wb") as f: # "w" works for text but not for PDF (needs "wb")
            #     f.write(content)

def clean(markdown: str) -> str:
    """Remove website code, but keep the readable words."""
    text = markdown

    # 1. Delete hidden comments:  <!-- note -->
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    # 2. Shortcode with a title: keep only the title
    text = re.sub(r'\{\{[%<][^}]*? (?:summary|title|header)="([^"]*)"[^}]*\}\}', r"\1\n", text)

    # 3. Delete all other shortcodes:  {{% /details %}}
    text = re.sub(r"\{\{[%<].*?\}\}", "", text)

    # 4. Delete <details> and <summary> tags, keep the words between them
    text = re.sub(r"</?(?:details|summary)[^>]*>", "", text)

    # 5. Links and images: [text](url) becomes text
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)

    # 6. Delete style labels at the end of a line:  {.text-danger #red}  or  {style="color: red" #red}
    text = re.sub(r" *\{(?:[#.:]|style=)[^}\n]*\} *$", "", text, flags=re.MULTILINE)

    return text


def load_page(doc: str) -> tuple[str, str]:
    """Return (title, clean markdown). The title is in the block between the --- lines."""
    _, front_matter, body = (HANDBOOK / doc).read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(front_matter)["title"], clean(body)

@cache
def load_chunks() -> list[Chunk]:
    """All chunks of all pages. This is what the search methods will use."""
    pages = yaml.safe_load(SOURCES.read_text())["handbook"]["pages"]
    chunks = [chunk for doc in pages for chunk in chunk_page(doc, *load_page(doc))]
    logger.info("loaded %d pages, cut into %d chunks", len(pages), len(chunks))
    return chunks


if __name__ == "__main__":
    download_missing(yaml.safe_load(SOURCES.read_text()))
    chunks = load_chunks()
    lengths = [count_tokens(c.text) for c in chunks]
    print(f"{len({c.doc for c in chunks})} pages, {len(chunks)} chunks")
    print(f"tokens per chunk: min {min(lengths)}, median {statistics.median(lengths):.0f}, max {max(lengths)}")
    for chunk in random.sample(chunks, 5):
        print(f"\n{'=' * 80}\n{chunk.id}\n\n{chunk.text}")
