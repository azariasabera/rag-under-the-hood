# rag-under-the-hood

I wanted to understand what happens inside a RAG system, so I built the search part without a search library (the models are pretrained) and measured each method on the same questions.

**Status:** text search is built and measured. Searching slides and generating answers come next.

**Data:** 52 pages of the [GitLab handbook](https://handbook.gitlab.com), split by heading into 1,106 chunks.

## Results

71 test questions, top 5 results, on a laptop without a GPU.

| Method | Recall@5 | MRR | Time per question |
|---|---|---|---|
| BM25 (keywords) | 0.662 | 0.567 | 37 ms |
| Semantic (one vector per chunk) | 0.866 | 0.736 | 40 ms |
| Hybrid (BM25 + semantic) | 0.838 | 0.680 | 101 ms |
| **ColBERT** (one vector per token) | **0.908** | 0.793 | 96 ms |
| Hybrid, reranked by ColBERT | **0.908** | 0.791 | 152 ms |
| Hybrid, reranked by a cross-encoder | 0.887 | **0.811** | 2,291 ms |
| Weaviate hybrid, ranked fusion | 0.810 | 0.675 | 37 ms |
| Weaviate hybrid, relative score fusion | 0.894 | 0.731 | 42 ms |

*Recall@5: how much of what I needed is in the first 5 results. MRR: how high the first correct result is (1 = always first).*

Recall@5 by type of question:

| | Exact terms (23) | Paraphrased (34) | Several sections (14) |
|---|---|---|---|
| BM25 | 0.957 | 0.412 | 0.786 |
| Semantic | 0.870 | 0.853 | 0.893 |
| Hybrid | 0.957 | 0.765 | 0.821 |
| ColBERT | 1.000 | 0.853 | 0.893 |

## What I found

**1. Hybrid search did not beat semantic search.** I expected it to. My hybrid adds up the ranks from both lists, so it rewards chunks that both methods like. A chunk that is 10th in both lists beats a chunk that is 1st in only one.

> *"A candidate mentions that they are pregnant. What should I do?"*
> The page says "protected class" and "pregnancy status", but never "pregnant". Semantic search puts it 1st, BM25 does not have it in its top 20, and hybrid drops it to 8th.

**2. BM25 is still useful for exact names.** For a question about the label `automation:due-date-override`, BM25 puts the right section 1st and semantic search 10th.

**3. Reranking repairs the hybrid list.** Both rerankers move the pregnancy example back to 1st. ColBERT reranking improved recall on 6 questions and made none worse. The cross-encoder has the best MRR but takes over 2 seconds.

**4. The way you combine the lists matters.** Weaviate's relative score fusion looks at the scores, not only the ranks. It had better recall than my hybrid on 5 questions and worse on none. With ranked fusion, the same idea as mine, Weaviate scored about the same as my version.

**My choice here is ColBERT alone:** the best recall, in under 0.1 seconds. The price is storage: 30 MB of vectors instead of 1.7 MB.

## What these numbers don't prove

- 71 questions is a small test. ColBERT beat semantic search on 6 questions and lost on 3, which could be chance. Hybrid lost to semantic search on 6 and won on 3, so that gap is not certain either.
- The paraphrased questions avoid the page's own words on purpose. That is hard on BM25, and it pulls hybrid down too.
- The questions were drafted with an LLM. A script checked that each supporting quote is in the cited section.
- For 2 of the 71 questions, no method finds the right section in its top 5. One is *"Do we name the person who caused an outage?"*. The answer is on a page about "blameless incident reviews", which never uses the word "outage".
- 12 more questions have no answer in the documents. They are not scored yet: search always returns something, so the test is whether the LLM says "I don't know".

## Run it

```bash
uv sync
uv run python -m src.load                                    # download and split the pages
docker compose up -d && uv run python -m src.weaviate_store  # only for the Weaviate rows
uv run python -m src.eval.run --method hybrid                # scores on the tuning questions
```

Each search method is one short file in [src/](src/). The scores for every question are in [results/](results/).

## Next

- [ ] Slides: does searching page images beat extracting their text?
- [ ] Answers with citations, and a check that the citations are right
- [ ] Make the search available to other AI tools through MCP

## Data and license

The handbook is published by GitLab under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is not stored here: a script downloads it. This project is not affiliated with GitLab.
