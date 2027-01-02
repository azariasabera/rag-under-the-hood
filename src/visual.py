"""
Turns slides into vectors, by looking at each page as a picture.

How it works
1. Draw every PDF page as an image.
2. The model cuts the image into small patches and gives a table: one row of 128 numbers per patch.
3. A question becomes a table too, one row per token. So maxsim from colbert.py can compare them.

Steps 1 and 2 need a GPU, so they run on Colab: see notebooks/encode_slides_colab.ipynb
The search at the bottom runs on my laptop, with the saved tables in data/cache/slides/.
"""

import json
import re
from functools import cache
from pathlib import Path

import numpy as np
import pypdfium2
from PIL import Image
from sentence_transformers import MultiVectorEncoder

from src.colbert import maxsim
from src.log import get_logger
from src.types import Hit

logger = get_logger(__name__)

MODEL = "ModernVBERT/colmodernvbert"
IMAGE_WIDTH = 2048  # the model resizes every page to this width, so we draw it that sharp
BATCH_SIZE = 4  # pages at once. Lower it if the GPU runs out of memory
QUESTIONS = Path("eval/questions.jsonl")
TABLES = Path("data/cache/slides")  # the files I copied from Google Drive


@cache
def load_model() -> MultiVectorEncoder:
    logger.info("loading model %s", MODEL)
    return MultiVectorEncoder(MODEL)  # uses the GPU if there is one


def draw_pages(pdf_path: Path, page_numbers: list[int] | None = None) -> dict[str, Image.Image]:
    """From page id ("q1_fy27#17") to its image. Page numbers start at 1. None means all pages."""
    pdf = pypdfium2.PdfDocument(pdf_path)
    images = {}
    for number in page_numbers or range(1, len(pdf) + 1):
        page = pdf[number - 1]  # the library counts from 0
        scale = IMAGE_WIDTH / page.get_width()
        images[f"{pdf_path.stem}#{number}"] = page.render(scale=scale).to_pil()
    return images


def encode_images(images: list[Image.Image]) -> list[np.ndarray]:
    """One table per image. Shape of each: (number of patches, 128)"""
    tables = load_model().encode_document(images, batch_size=BATCH_SIZE, convert_to_numpy=True)
    return [table.astype(np.float16) for table in tables]


def encode_questions(questions: list[str]) -> list[np.ndarray]:
    """One table per question. Shape of each: (number of tokens, 128)"""
    tables = load_model().encode_query(questions, convert_to_numpy=True)
    return [table.astype(np.float16) for table in tables]


def save_tables(path: Path, ids: list[str], tables: list[np.ndarray]) -> None:
    """Save all tables as one long table. "ends" says where each one stops, "ids" whose it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(table) for table in tables])
    # Write under another name first. If Colab stops halfway, we don't mistake it for a finished file
    unfinished = path.with_name("unfinished.npz")
    np.savez(unfinished, vectors=np.concatenate(tables), ends=ends, ids=ids)
    unfinished.replace(path)
    logger.info("saved %d tables to %s", len(ids), path)


def load_tables(path: Path) -> dict[str, np.ndarray]:
    """From id to its table of vectors."""
    saved = np.load(path)
    tables = np.split(saved["vectors"], saved["ends"][:-1])
    return dict(zip(saved["ids"].tolist(), tables))


def encode_deck(pdf_path: Path, folder: Path) -> None:
    """Encode all pages of one deck and save them. Skips a deck that is already done."""
    path = folder / f"{pdf_path.stem}.npz"
    if path.exists():
        logger.info("%s is already done", path)
        return
    images = draw_pages(pdf_path)
    save_tables(path, list(images), encode_images(list(images.values())))


def load_slide_questions() -> dict[str, str]:
    """From question id to question, only the ones about slides."""
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    return {q["id"]: q["question"] for q in questions if q["type"] in ("slide_text", "slide_visual")}


def encode_slide_questions(folder: Path) -> None:
    """Encode the slide questions too, so the evaluation doesn't need this model on my laptop."""
    questions = load_slide_questions()
    save_tables(folder / "questions.npz", list(questions), encode_questions(list(questions.values())))


@cache
def load_index() -> dict[str, np.ndarray]:
    """From page id to its table, for all decks. Back to float32: computing with float16 is slow."""
    index = {}
    for path in sorted(TABLES.glob("q?_fy??.npz")):
        for page_id, table in load_tables(path).items():
            index[page_id] = table.astype(np.float32)
    return index


@cache
def load_saved_questions() -> dict[str, np.ndarray]:
    """From question (the text) to its table."""
    tables = load_tables(TABLES / "questions.npz")
    return {text: tables[id].astype(np.float32) for id, text in load_slide_questions().items()}


def find_decks(question: str, decks: list[str]) -> tuple[str, list[str]]:
    """
    Find the quarter and the year in the question. Return the question without them, and the decks to boost.

    "How did revenue grow in Q2 FY27?" gives "How did revenue grow?" and ["q1_fy27", "q2_fy27"]
    The deck before comes along because GitLab forecasts Q2 in the Q1 deck. Nothing found: no decks.

    Limitation: this only knows fixed ways of writing. It misses "last quarter" or "this summer", it reads every year
    as a fiscal year, and it doesn't know if you ask for a forecast or a result.
    The better way: when the router picks slides, a small LLM call reads the question and returns the quarter and the
    year as fixed options (an enum). Then we boost those decks. That costs one more request per slide question.
    """
    # How people write a quarter: Q4, quarter 4, quarter-4, 4th quarter, fourth quarter
    # and a year: FY27, FY2027, fiscal year 2027, year-27, 2027, or only 27 right after a quarter (Q4 27)
    # Each one also takes the small words in front of it, so "in the Q4" disappears completely
    BEFORE = r"(?:\b(?:in|for|of|during) )?(?:\bthe )?"
    QUARTER = re.compile(BEFORE + r"(?:\bQ-?|\bquarter[- ]?)([1-4])(?!\d)"
                        r"|" + BEFORE + r"\b(first|second|third|fourth|[1-4](?:st|nd|rd|th))[- ]quarter\b", re.IGNORECASE)
    YEAR = re.compile(BEFORE + r"(?:FY|\bfiscal(?: year)?|(?<!-)\byear)[- ]?(?:20)?(\d\d)\b"
                    r"|" + BEFORE + r"\b20(\d\d)\b"
                    r"|(?<=Q[1-4]) (\d\d)\b(?!%)", re.IGNORECASE)
    NUMBERS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}

    # "last quarter of 2026" is Q4, but "last quarter" alone means the latest one, so we leave that
    question = re.sub(r"\blast quarter of\b", "Q4 of", question, flags=re.IGNORECASE)

    # findall gives one group per way of writing, and only one of them is filled
    quarters = {"".join(groups).lower() for groups in QUARTER.findall(question)}
    quarters = {NUMBERS.get(quarter, quarter[0]) for quarter in quarters}  # "second" and "2nd" become "2"
    years = {"".join(groups) for groups in YEAR.findall(question)}
    if not quarters and not years:
        return question, []

    # Oldest first, otherwise "the deck before" is the wrong one. "q3_fy26" sorts by 26, then by 3
    decks = sorted(decks, key=lambda deck: (deck[-2:], deck[1]))
    wanted = set()
    for i, deck in enumerate(decks):
        # quarters is set of strings of numbers 1,2,3,4 like {'1','2'}
        # years is set of strings of last two numbers of a year like {'26'}
        # Only a quarter in the question? Then any year is fine, and the other way around
        if (not quarters or deck[1] in quarters) and (not years or deck[-2:] in years):
            wanted.update(decks[max(i - 1, 0) : i + 1])  # this deck and the one before
    if not wanted:
        return question, []

    # removing the quarter and fiscal year info from the question 
    short = QUARTER.sub("", YEAR.sub("", question))
    short = re.sub(r"\s+([?.,]|$)", r"\1", short)  # no space before a question mark
    return re.sub(r"\s+", " ", short).strip(), [deck for deck in decks if deck in wanted]


def search(query: str, k: int, boost_quarter: bool = True) -> list[Hit]:
    """
    Score all pages with maxsim. If the question names a quarter or a year, boost the decks of that time.

    The boost is rank fusion, like in hybrid.py: score = 1 / rank among all pages + 1 / rank among the boosted pages.
    Pages of other decks only get the first part. So they can still win, but they have to be near the top.
    No 60 + rank here: then being in both lists always wins, and no page of another deck can reach the top 5.
    """
    pages = load_index()
    boosted_decks = []
    if boost_quarter:
        query, boosted_decks = find_decks(query, list({page_id.split("#")[0] for page_id in pages}))

    question = load_saved_questions().get(query)
    if question is None:  # not encoded on Colab, so we need the model
        question = encode_questions([query])[0].astype(np.float32)

    scores = {page_id: float(maxsim(question, table)) for page_id, table in pages.items()}
    if boosted_decks:
        # RRF (reciprocal rank fusion) style
        all_pages = sorted(scores, key=lambda page_id: scores[page_id], reverse=True)  # best page first
        boosted_pages = [page_id for page_id in all_pages if page_id.split("#")[0] in boosted_decks]
        scores = {page_id: 1 / rank for rank, page_id in enumerate(all_pages, start=1)}
        for rank, page_id in enumerate(boosted_pages, start=1):
            scores[page_id] += 1 / rank

    best_ids = sorted(scores, key=lambda page_id: scores[page_id], reverse=True)[:k]
    return [Hit(id=page_id, score=scores[page_id], rank=rank) for rank, page_id in enumerate(best_ids, start=1)]
