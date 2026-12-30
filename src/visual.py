"""
Turns slides into vectors, by looking at each page as a picture.

How it works
1. Draw every PDF page as an image.
2. The model cuts the image into small patches and gives a table: one row of 128 numbers per patch.
3. A question becomes a table too, one row per token. So maxsim from colbert.py can compare them.

This needs a GPU, so it runs on Colab: see notebooks/02_encode_slides_colab.ipynb
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pypdfium2
from PIL import Image
from sentence_transformers import MultiVectorEncoder

from src.log import get_logger

logger = get_logger(__name__)

MODEL = "ModernVBERT/colmodernvbert"
IMAGE_WIDTH = 2048  # the model resizes every page to this width, so we draw it that sharp
BATCH_SIZE = 4  # pages at once. Lower it if the GPU runs out of memory
QUESTIONS = Path("eval/questions.jsonl")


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


def encode_slide_questions(folder: Path) -> None:
    """Encode the slide questions too, so my laptop never needs this model."""
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    slides = [q for q in questions if q["type"] in ("slide_text", "slide_visual")]
    tables = encode_questions([q["question"] for q in slides])
    save_tables(folder / "questions.npz", [q["id"] for q in slides], tables)
