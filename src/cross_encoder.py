"""
Reranking: take the best 20 chunks from hybrid search and sort them again, more carefully.

How it works
1. Hybrid search gives us 20 candidates.
2. The cross-encoder reads the question and one chunk together and gives one score:.
3. Sort the 20 by that score.

But if the right chunk is not in the 20, it stays lost.
"""

from functools import cache

from sentence_transformers import CrossEncoder

from src import hybrid
from src.load import load_chunks
from src.log import get_logger
from src.types import Hit

logger = get_logger(__name__)

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CANDIDATES = 20  # how many chunks the cross-encoder reads per question


@cache
def load_model() -> CrossEncoder:
    logger.info("loading model %s", MODEL)
    return CrossEncoder(MODEL, device="cpu")


@cache
def load_texts() -> dict[str, str]:
    """From chunk id to its text."""
    return {chunk.id: chunk.text for chunk in load_chunks()}


def score_pairs(question: str, texts: list[str]) -> list[float]:
    """One score per text. Higher means it answers the question better."""
    pairs = [(question, text) for text in texts]
    return load_model().predict(pairs, show_progress_bar=False).tolist()


def rerank(question: str, hits: list[Hit], k: int) -> list[Hit]:
    """Sort the hits again by the cross-encoder's score and return the k best."""
    if not hits:
        return []
    ids = [hit.id for hit in hits]
    texts = [load_texts()[chunk_id] for chunk_id in ids]
    scores = score_pairs(question, texts)

    pairs = list(zip(scores, ids))
    pairs.sort(key=lambda pair: pair[0], reverse=True)  # highest score first

    reranked = []
    for rank, (score, chunk_id) in enumerate(pairs[:k], start=1):
        reranked.append(Hit(id=chunk_id, score=score, rank=rank))
    return reranked


def search(query: str, k: int) -> list[Hit]:
    """Hybrid search first, then rerank its best hits."""
    return rerank(query, hybrid.search(query, CANDIDATES), k)


if __name__ == "__main__":
    question = "What is the deadline for submitting the MATB1 certificate?"
    print(question)
    for hit in search(question, k=5):
        print(f"{hit.rank}: {hit.id} (score {hit.score:.3f})")
