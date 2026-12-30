"""
ColBERT search

How it works
1. The model turns every chunk into a table: one row of 96 numbers per token.
2. The question becomes a table too (always 32 rows, the model fills up short questions).
3. maxsim compares the question with every chunk. Highest score wins.

To run: uv run python -m src.colbert
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
from sentence_transformers import MultiVectorEncoder

from src import hybrid
from src.load import load_chunks
from src.log import get_logger
from src.types import Hit

logger = get_logger(__name__)

MODEL = "answerdotai/answerai-colbert-small-v1"
CANDIDATES = 20  # how many chunks we rerank per question
VECTORS_FILE = Path("data/cache/colbert_vectors.npz")
TEXTS_FILE = Path("data/cache/colbert_texts.json")


@cache
def load_model() -> MultiVectorEncoder:
    logger.info("loading model %s", MODEL)
    model = MultiVectorEncoder(MODEL, device="cpu")
    model[0].document_length = 512  # default is 300, which would cut off our longest chunks
    return model


def encode_question(question: str) -> np.ndarray:
    """Shape: (32, 96)"""
    return load_model().encode_query(question, convert_to_numpy=True, show_progress_bar=False)


def encode_texts(texts: list[str]) -> list[np.ndarray]:
    """One table per text. Shape of each: (number of tokens, 96)"""
    tables = load_model().encode_document(texts, convert_to_numpy=True, show_progress_bar=True)
    return [table.astype(np.float16) for table in tables]


def load_vectors(texts: list[str]) -> list[np.ndarray]:
    """Read the saved vectors. If there are none, or the texts changed, make new ones."""
    if VECTORS_FILE.exists() and TEXTS_FILE.exists():
        if json.loads(TEXTS_FILE.read_text()) == texts:
            logger.info("using saved vectors from %s", VECTORS_FILE)
            saved = np.load(VECTORS_FILE)
            # All tables are saved as one long table. "ends" says where each one stops
            return np.split(saved["vectors"], saved["ends"][:-1])

    logger.info("no saved vectors for these texts, encoding %d (takes a few minutes)", len(texts))
    tables = encode_texts(texts)

    VECTORS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(table) for table in tables])
    np.savez(VECTORS_FILE, vectors=np.concatenate(tables), ends=ends)
    TEXTS_FILE.write_text(json.dumps(texts))
    logger.info("saved vectors to %s", VECTORS_FILE)
    return tables


@cache
def load_index() -> dict[str, np.ndarray]:
    """From chunk id to its table of vectors."""
    chunks = load_chunks()
    tables = load_vectors([chunk.text for chunk in chunks])
    # Back to float32: computing with float16 is slow
    return {chunk.id: table.astype(np.float32) for chunk, table in zip(chunks, tables)}


def maxsim(question_vectors: np.ndarray, chunk_vectors: np.ndarray) -> float:
    """
    question_vectors: shape (question tokens, 96)
    chunk_vectors:    shape (chunk tokens, 96)
    """
    score = 0.0
    """
    # Using loop
    for qvec in question_vectors:
        temp_score = float("-inf")
        for cvec in chunk_vectors:
            dot_prod = qvec @ cvec # or np.dot(qvec, cvec)
            if dot_prod > temp_score:
                temp_score = dot_prod
        score += temp_score
    """
    similarity_matrix = question_vectors @ chunk_vectors.T  # shape: (question tokens, chunk tokens)
    best_matches = similarity_matrix.max(axis=1)
    score = best_matches.sum()
        
    return score


def rank_chunks(question: str, ids: list[str], k: int) -> list[Hit]:
    """Score these chunks with maxsim and return the k best."""
    index = load_index()
    question_vectors = encode_question(question)

    pairs = []
    for chunk_id in ids:
        pairs.append((float(maxsim(question_vectors, index[chunk_id])), chunk_id))
    pairs.sort(key=lambda pair: pair[0], reverse=True)  # highest score first

    hits = []
    for rank, (score, chunk_id) in enumerate(pairs[:k], start=1):
        hits.append(Hit(id=chunk_id, score=score, rank=rank))
    return hits


def search(query: str, k: int) -> list[Hit]:
    """Score all chunks."""
    return rank_chunks(query, list(load_index()), k)


def rerank_hybrid(query: str, k: int) -> list[Hit]:
    """Hybrid search first, then ColBERT sorts its best hits again."""
    candidates = [hit.id for hit in hybrid.search(query, CANDIDATES)]
    return rank_chunks(query, candidates, k)


if __name__ == "__main__":
    tables = load_vectors([chunk.text for chunk in load_chunks()])
    print(f"{len(tables)} chunks, {sum(len(table) for table in tables)} vectors")
    print(f"index size: {VECTORS_FILE.stat().st_size / 1e6:.0f} MB")

    
    question = "What is the deadline for submitting the MATB1 certificate?"
    print(question)
    for hit in search(question, k=5):
        print(f"{hit.rank}: {hit.id} (score {hit.score:.3f})")
