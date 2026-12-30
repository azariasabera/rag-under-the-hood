"""
Turns slides into vectors, by looking at each page as a picture.

How it works
1. Draw every PDF page as an image.
2. The model cuts the image into small patches and gives a table: one row of 128 numbers per patch.
3. A question becomes a table too, one row per token. So maxsim from colbert.py can compare them.

Steps 1 and 2 need a GPU, so they run on Colab: see notebooks/02_encode_slides_colab.ipynb
The search at the bottom runs on my laptop, with the saved tables in data/cache/slides/.
"""

import json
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


def search(query: str, k: int) -> list[Hit]:
    """Score all pages with maxsim. Only a question that isn't saved needs the model."""
    question = load_saved_questions().get(query)
    if question is None:
        question = encode_questions([query])[0].astype(np.float32)

    pairs = [(float(maxsim(question, table)), page_id) for page_id, table in load_index().items()]
    pairs.sort(key=lambda pair: pair[0], reverse=True)  # highest score first
    return [Hit(id=page_id, score=score, rank=rank) for rank, (score, page_id) in enumerate(pairs[:k], start=1)]
