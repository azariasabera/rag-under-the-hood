"""
The simple way to search slides: take the text out of each PDF page and search in that.
Image search (visual.py) has to beat this, otherwise it isn't worth the trouble.

A page is treated like one handbook chunk, and the search functions are the same ones.
Numbers and names that are drawn as a picture are missing from this text.
"""

from functools import cache

import numpy as np
import pypdfium2

from src import bm25, colbert, encode, hybrid, semantic
from src.load import SLIDES
from src.types import Hit


@cache
def load_pages() -> dict[str, str]:
    """From page id ("q1_fy27#17") to the text on that page."""
    pages = {}
    for path in sorted(SLIDES.glob("*.pdf")):
        for number, page in enumerate(pypdfium2.PdfDocument(path), start=1):
            pages[f"{path.stem}#{number}"] = page.get_textpage().get_text_bounded()
    return pages


@cache
def load_semantic_vectors() -> np.ndarray:
    return encode.encode_texts(list(load_pages().values()))


@cache
def load_colbert_tables() -> list[np.ndarray]:
    return [table.astype(np.float32) for table in colbert.encode_texts(list(load_pages().values()))]


def search_bm25(query: str, k: int) -> list[Hit]:
    words = [bm25.tokenize(text) for text in load_pages().values()]
    weights = bm25.get_idf_weights(words)
    average_length = sum(len(w) for w in words) / len(words)
    scores = [bm25.score_chunk(bm25.tokenize(query), w, weights, average_length) for w in words]
    return bm25.find_best(scores, list(load_pages()), k)


def search_semantic(query: str, k: int) -> list[Hit]:
    return semantic.find_closest(encode.encode_question(query), load_semantic_vectors(), list(load_pages()), k)


def search_hybrid(query: str, k: int) -> list[Hit]:
    rankings = [search_bm25(query, hybrid.CANDIDATES), search_semantic(query, hybrid.CANDIDATES)]
    return hybrid.fuse(rankings, [1 - hybrid.BETA, hybrid.BETA], k)


def search_colbert(query: str, k: int) -> list[Hit]:
    question = colbert.encode_question(query)
    scores = [float(colbert.maxsim(question, table)) for table in load_colbert_tables()]
    return bm25.find_best(scores, list(load_pages()), k)
