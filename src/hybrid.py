"""
Hybrid search: combine the BM25 ranking and the semantic ranking into one
via Reciprocal Rank Fusion.

RRF :
    score[document] = 1 / (K + rank[document])
    K controls how much the 1st place dominates overall ranking.
    If K=0, 1st place is 10x better than 10th place, if K=50, 1st place is only 1.2x better than 10th place.

For hybrid: score[document] = BETA*score_semantic[document] + (1-BETA)*score_bm25[document]
BETA balances the contribution of each search method.

We fuse the ranks instead of scores because BM25 and semantic search give scores in different scales.
"""

from src import bm25, semantic
from src.types import Hit

K = 60
BETA = 0.5 # equal contribution
CANDIDATES = 20  # how many hits we take from each search

def fuse(rankings: list[list[Hit]], weights: list[float], k: int) -> list[Hit]:
    """Combine several rankings and return the k best chunks, best first, with new scores and ranks.
    weights[i] says how much rankings[i] counts."""
    scores = {}
    for ranking, weight in zip(rankings, weights):
        for hit in ranking:
            scores[hit.id] = scores.get(hit.id, 0) + weight * 1 / (K + hit.rank)

    best_ids = sorted(scores, key=lambda s: scores[s], reverse=True)[:k]
    hits = []
    for rank, chunk_id in enumerate(best_ids, start=1):
        hits.append(Hit(id=chunk_id, score=scores[chunk_id], rank=rank))
    return hits


def search(query: str, k: int) -> list[Hit]:
    """Get CANDIDATES hits from bm25 and from semantic, then fuse them."""
    bm25_hits = bm25.search(query, CANDIDATES)
    semantic_hits = semantic.search(query, CANDIDATES)
    return fuse([bm25_hits, semantic_hits], [1 - BETA, BETA], k)


if __name__ == "__main__":
    question = "What is the deadline for submitting the MATB1 certificate?"
    print(question)
    for hit in search(question, k=5):
        print(f"{hit.rank}: {hit.id} (score {hit.score:.4f})")
