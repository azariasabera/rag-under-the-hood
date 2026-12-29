"""
Keyword search (BM25): find the chunks that share the most important words with the question.

BM25 formula I use:
    score[word] = IDF * TF*(K1 + 1)/(TF +  K1*(1 - B + B*(length/average_length)))

    K1 controls how much TF influences the score. Usually bn 1.2 and 2.0, I use 1.5.
    B controls how much long chunks are penalized. Between 0 (no penalty) and 1 (full penalty), I use 0.75.
    

For IDF I use Lucene's BM25 IDF:
    IDF = ln(1 + (N - DF + 0.5)/(DF + 0.5))
    N = number of chunks, DF = number of chunks that contain the word
    1 is added to avoid negative IDF for words that are in more than half of the chunks.
    0.5 is added to avoid division by zero for words that are in no chunk at all.

For TF, I use just raw count of the word in the chunk.
"""

import math
import re
from functools import cache

from src.load import load_chunks
from src.types import Hit

K1 = 1.5  # how much repeating a word still helps
B = 0.75  # how much long chunks are penalized


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, no punctuation: "Hotel: $300!" -> ["hotel", "300"]"""
    # Here I don't use bge-small's tokenizer because it cuts rare words 
    # into pieces ("matb1" -> "mat", "##b", "##1")
    return re.findall(r"[a-z0-9]+", text.lower())


def get_idf_weights(chunks_words: list[list[str]]) -> dict[str, float]:
    """Step 2: the IDF of every word. chunks_words[i] is the list of words of chunk i.
    For weight i.e. IDF(word), I use Lucene's BM25 IDF."""
    df = {}
    for words in chunks_words:
        for word in set(words):  # set: a word counts once per chunk
            df[word] = df.get(word, 0) + 1

    n_chunks = len(chunks_words)
    weights = {}
    for word, count in df.items():
        weights[word] = math.log(1 + (n_chunks - count + 0.5) / (count + 0.5))
    return weights


def score_chunk(question_words: list[str], chunk_words: list[str], weights: dict[str, float], average_length: float) -> float:
    """Step 3: the score of one chunk. A word that is in no chunk at all adds 0."""
    length_penalty = 1 - B + B * len(chunk_words) / average_length
    score = 0.0
    for word in question_words:
        idf = weights.get(word, 0) # 0 if the word is not in any chunk
        tf = chunk_words.count(word) # basic count
        score += idf * tf * (K1 + 1) / (tf + K1 * length_penalty)
    return score


def find_best(scores: list[float], ids: list[str], k: int) -> list[Hit]:
    """Step 4: the k best chunks, best first. Skip chunks with score 0: they share no word with the question."""
    pairs = []
    for score, chunk_id in zip(scores, ids):
        if score > 0:
            pairs.append((score, chunk_id))
    pairs.sort(key=lambda pair: pair[0], reverse=True)  # highest score first

    hits = []
    for rank, (score, chunk_id) in enumerate(pairs[:k], start=1):
        hits.append(Hit(id=chunk_id, score=score, rank=rank))
    return hits


@cache  # cut the chunks into words only once
def load_index() -> tuple[list[str], list[list[str]], dict[str, float], float]:
    """Return the chunk ids, the words of each chunk, the word weights and the average chunk length."""
    chunks = load_chunks()
    ids = [chunk.id for chunk in chunks]
    chunks_words = [tokenize(chunk.text) for chunk in chunks]
    average_length = sum(len(words) for words in chunks_words) / len(chunks_words)
    return ids, chunks_words, get_idf_weights(chunks_words), average_length


def search(query: str, k: int) -> list[Hit]:
    """Score every chunk for this question and return the k best."""
    ids, chunks_words, weights, average_length = load_index()
    question_words = tokenize(query)
    scores = [score_chunk(question_words, words, weights, average_length) for words in chunks_words]
    return find_best(scores, ids, k)


if __name__ == "__main__":
    question = "What is the deadline for submitting the MATB1 certificate?"
    print(question)
    for hit in search(question, k=5):
        print(f"{hit.rank}: {hit.id} (score {hit.score:.3f})")