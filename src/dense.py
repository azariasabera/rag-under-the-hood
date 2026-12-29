"""
Semantic search: find the chunks whose meaning is closest to the question.

How it works
1. Turn the question into a vector.
2. Compare it with every chunk vector, using the dot product.
   Our vectors all have length 1, so the dot product IS the cosine similarity.
3. Return the k chunks with the highest score.

Tiny example with 2 numbers per vector instead of 384:
    question = [1, 0]
    chunk a  = [0, 1]      ->  1*0   + 0*1   = 0.0   (nothing in common)
    chunk b  = [1, 0]      ->  1*1   + 0*0   = 1.0   (same direction)
    chunk c  = [0.6, 0.8]  ->  1*0.6 + 0*0.8 = 0.6
    best 2: b, then c
"""

import numpy as np

from src.types import Hit
from src.load import load_chunks
from src.encode import encode_question, load_vectors

from functools import cache

@cache  # so that it doesn't run everytime from scratch
def load_index() -> tuple[list[str], np.ndarray]:
    """Return the chunk ids and their vectors."""
    chunks = load_chunks()
    ids = [chunk.id for chunk in chunks]
    texts = [chunk.text for chunk in chunks]
    return ids, load_vectors(texts)


def find_closest(question_vector: np.ndarray, vectors: np.ndarray, ids: list[str], k: int) -> list[Hit]:
    """
    Return the k best chunks, best first. Ranks start at 1.

    question_vector: shape (384,)
    vectors:         shape (number of chunks, 384)
    ids:             ids[i] is the chunk id of vectors[i]
    """
    # cosine similarity (since norm of vectors is 1, dot product is cosine similarity)
    scores = vectors @ question_vector  # shape (number of chunks,)
    best_indices = np.argsort(scores)[-k:][::-1]  # indices of the k best scores, best first
    hits = []
    for rank, index in enumerate(best_indices, start=1):
        hits.append(Hit(id=ids[index], score=float(scores[index]), rank=rank))
    return hits


def search(query: str, k: int) -> list[Hit]:
    """Load chunks and vectors, encode the question, then call find_closest."""
    ids, vectors = load_index()
    question_vector = encode_question(query)
    return find_closest(question_vector, vectors, ids, k)


if __name__ == '__main__':
    import json

    rows = []
    with open("eval/questions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():                   # skip empty lines
                rows.append(json.loads(line))  # text -> dictionary]
    id, question = rows[32]["id"], rows[32]["question"]
    print(f"{id}: {question}")

    hits = search(question, k=5)
    for hit in hits:
        print(f"{hit.rank}: {hit.id} (score {hit.score:.3f})")
        print(f"    {next(chunk.text for chunk in load_chunks() if chunk.id == hit.id)}")
        print()
