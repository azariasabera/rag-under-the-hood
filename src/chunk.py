"""
Cuts handbook pages into chunks, the small pieces we search in.

How it works
1. Split the page at its headings. A chunk never mixes two sections.
2. If section fits in 350 tokens, then it stays one chunk.
3. Too long? Fill a chunk paragraph by up to 350 tokens, and the next chunk begins
    with the last 50 tokens from the last chunk and fills up to 350 tokens, and so on.
4. Put the page title and headings on top of each chunk, like "Expenses > Travel > Hotels".
   E.g. "The limit is $300" is ambiguous if we can't see it's about hotels.

Example: a 500-token section gives two chunks of about 350 and 200 tokens
(150 left over + 50 repeated). Not exactly, because we cut between paragraphs.

Why 350? bge-small reads 512 tokens at most and silently ignores the rest.
350 leaves room for the headings on top, and keeps a chunk about one thing.

Why not the other ways?
- Fixed size only: simple, but cuts through sentences and mixes topics.
- Every newline: may lead to tons of tiny chunks with no context.
- Semantic (cut where the meaning changes): needs extra embedding work, and the
fact that our handbook is in Markdown makes it easy to find the sections anyway.
"""

import re
from functools import cache

from tokenizers import Tokenizer

from src.types import Chunk

MODEL = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 350  # text only, the headings on top come extra
OVERLAP = 50


@cache
def tokenizer() -> Tokenizer:
    """bge-small's own tokenizer, so we count tokens the way the model does."""
    tok = Tokenizer.from_pretrained(MODEL)
    tok.no_truncation()  # otherwise it stops counting at 512
    tok.no_padding()
    return tok


def token_spans(text: str) -> list[tuple[int, int]]:
    """Where each token starts and ends in the text."""
    return tokenizer().encode(text, add_special_tokens=False).offsets


def count_tokens(text: str) -> int:
    return len(token_spans(text))


def split_by_heading(markdown: str) -> list[tuple[list[str], str]]:
    """Return list of (headings' titles, text) for each section and subsection of the page."""
    sections = []
    path = []   # list of (level, title)
    lines = []
    in_code = False

    def get_section_text():
        text = "\n".join(lines).strip()
        if text:
            # title is from the ancestor heading up to the current heading
            # by ancestor I mean, for example, if current heading is ### then the ancestors are # and ##, the headings above it
            titles = [title for level, title in path]
            sections.append((titles, text))
        lines.clear()

    for line in markdown.splitlines():
        if in_code:
            # Inside a block: a marker at the end of the line closes it
            if re.search(r"(```|~~~)\s*$", line):
                in_code = False
        elif re.match(r"\s*(```|~~~)", line):
            # Outside a block: a marker at the start opens one,
            # unless there is a second marker on the same line like "```python ... ```"
            if not re.search(r"(```|~~~).*(```|~~~)", line):
                in_code = True

        match = re.match(r"(#{1,6})\s+(.+)", line)
        if match and not in_code:
            get_section_text()
            level = len(match[1])
            title = match[2].strip()

            # Keep only headings of higher level (e.g. # and ## for ###) than the current one, then add the current heading
            # this is usedul in `get_section_text` to know the full path of headings leading to this section
            path = [p for p in path if p[0] < level]
            path.append((level, title))
        else:
            lines.append(line)

    get_section_text()  # the last section
    return sections


def split_into_pieces(text: str, limit: int) -> list[str]:
    """Paragraphs. If one is too long (big table or list): its lines."""
    pieces = []
    for paragraph in re.split(r"\n\s*\n", text): # two newlines, maybe with spaces in between
        if count_tokens(paragraph) <= limit:
            pieces.append(paragraph + "\n\n")
            continue
        for line in paragraph.splitlines(): # splitlines() same as split(r"\n")
            spans = token_spans(line)
            # Nearly always one round. Only a giant line gets cut in the middle
            for i in range(0, len(spans), limit):
                part = spans[i : i + limit]
                start_idx = part[0][0]
                end_idx = part[-1][1]
                pieces.append(line[start_idx:end_idx] + "\n")
        pieces[-1] += "\n"
    return pieces


def split_long_text(text: str, max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP) -> list[str]:
    """Step 2 and 3 from the top of this file."""
    if count_tokens(text) <= max_tokens:
        return [text]
    chunks = []
    current = ""
    # I make max_tokens - overlap because we will add the last overlap tokens 
    # from the previous chunk to the next chunk at `start = token_spans(current)[-overlap:][0][0]`
    for piece in split_into_pieces(text, max_tokens - overlap):
        if current and count_tokens(current + piece) > max_tokens:
            chunks.append(current.strip())
            start = token_spans(current)[-overlap:][0][0]
            current = current[start:] + piece
        else:
            current += piece
    return chunks + [current.strip()]


def chunk_page(doc: str, title: str, markdown: str) -> list[Chunk]:
    """All chunks of one page."""
    chunks = []
    for headings, text in split_by_heading(markdown):
        top = " > ".join([title, *headings])
        section = headings[-1] if headings else title
        for part in split_long_text(text):
            chunks.append(Chunk(f"{doc}#{len(chunks)}", doc, section, f"{top}\n\n{part}"))
    return chunks
