# rag-under-the-hood

I wanted to understand what happens inside a RAG system, so I built the search part without a search library (the models are pretrained) and measured each method on the same questions.

**Status:** search over text and slides is built and measured. Generating answers comes next.

**Data:** 52 pages of the [GitLab handbook](https://handbook.gitlab.com), split by heading into 1,106 chunks, and 5 of GitLab's quarterly [investor slide decks](https://ir.gitlab.com) (169 pages).

## Results: handbook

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

## Results: slides

From the slides I prepared 22 test questions. 11 of them were from the pictures (like a chart) and some were from the text. So I explored whether it is better to search a slide as a picture, or to take its text out and search that.

| Method | Recall@5, text | Recall@5, picture | MRR, text | MRR, picture |
|---|---|---|---|---|
| Text: BM25 | 0.818 | 0.545 | 0.677 | 0.580 |
| Text: semantic | 0.727 | 0.636 | 0.661 | 0.576 |
| Text: hybrid | 0.727 | 0.818 | 0.682 | 0.653 |
| Text: ColBERT | 0.727 | 0.727 | 0.742 | 0.552 |
| **Pictures: ColBERT on image patches** | 0.727 | 0.818 | 0.619 | 0.591 |

*Text: the answer is in the slide's text (11 questions). Picture: the answer is only visible in the picture (11 questions).*

**Pictures did not beat text at finding the right page.** I expected them to win on charts. But a chart page still has a title, like "Run-Rate Revenue", and it seems enough to find it. The number itself is missing from the text, so I expect pictures to matter more in the next step, when an LLM has to read the answer.


## What these numbers don't prove

- 71 questions is a small test. ColBERT beat semantic search on 6 questions and lost on 3, which could be chance. Hybrid lost to semantic search on 6 and won on 3, so that gap is not certain either.
- 22 slide questions is even smaller: one question changes a column of 11 by 0.09. Pictures and text also use different models, so this compares two whole approaches.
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

## Models I used

| Used for | Model |
|---|---|
| Semantic search (bi-encoder) | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Reranking (cross-encoder) | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |
| ColBERT on text | [answerai-colbert-small-v1](https://huggingface.co/answerdotai/answerai-colbert-small-v1) |
| ColBERT on slide pictures | [colmodernvbert](https://huggingface.co/ModernVBERT/colmodernvbert) |

The first three run on my laptop. The picture model needs a GPU, so [this notebook](notebooks/02_encode_slides_colab.ipynb) runs it on Colab. It encodes the slides and also the slide questions, because a question and a page can only be compared if the same model encoded both. The search itself runs on my laptop.

## Next

- [ ] Pick handbook or slides for each question
- [ ] Answers with citations, and a check that the citations are right
- [ ] Make the search available to other AI tools through MCP

## Data and license

The handbook is published by GitLab under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The slides are copyright GitLab Inc. Neither is stored here: a script downloads both. This project is not affiliated with GitLab.
