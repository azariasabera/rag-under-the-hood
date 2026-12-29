"""
Turns text into vectors (lists of 384 numbers), so we can compare meaning.

How it works
1. The model (bge-small) encodes semantics into a vector of 384 numbers.
2. It is done once for all chunks and the result are saved in data/cache/.
3. A question is turned into a vector the same way.

Row 0 of the vectors belongs to chunk 0, row 1 to chunk 1, and so on.

To run: uv run python -m src.encode
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunk import MODEL
from src.load import load_chunks
from src.log import get_logger

logger = get_logger(__name__)

VECTORS_FILE = Path("data/cache/handbook_vectors.npy")
TEXTS_FILE = Path("data/cache/handbook_texts.json")

# In https://huggingface.co/BAAI/bge-small-en-v1.5 it is suggested to add query instructions to the question, 
# so the model knows what to do. The instruction is not needed for the chunks, only for the question.
QUESTION_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@cache  # load the model only once, then reuse it
def load_model() -> SentenceTransformer:
    logger.info("loading model %s", MODEL)
    return SentenceTransformer(MODEL, device="cpu")


def encode_question(question: str) -> np.ndarray:
    """One question becomes one vector. Shape: (384,)"""
    return load_model().encode(QUESTION_INSTRUCTION + question)


def encode_texts(texts: list[str]) -> np.ndarray:
    """Many texts become a table, one row per text. Shape: (number of texts, 384)"""
    return load_model().encode(texts, show_progress_bar=True)


def load_vectors(texts: list[str]) -> np.ndarray:
    """Read the saved vectors. If there are none, or the texts changed, make new ones."""
    if VECTORS_FILE.exists() and TEXTS_FILE.exists():
        saved_texts = json.loads(TEXTS_FILE.read_text())
        if saved_texts == texts:
            logger.info("using saved vectors from %s", VECTORS_FILE)
            return np.load(VECTORS_FILE)

    logger.info("no saved vectors for these texts, encoding %d (takes a few minutes)", len(texts))
    vectors = encode_texts(texts)

    VECTORS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS_FILE, vectors)
    TEXTS_FILE.write_text(json.dumps(texts))
    logger.info("saved vectors to %s", VECTORS_FILE)
    return vectors


if __name__ == "__main__":
    texts = []
    for chunk in load_chunks():
        texts.append(chunk.text)

    vectors = load_vectors(texts)
    print("shape:", vectors.shape)
    print("first 5 numbers of chunk 0:", vectors[0][:5])
    print("length of vector 0:", np.linalg.norm(vectors[0]))
