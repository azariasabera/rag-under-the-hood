# rag-under-the-hood

I wanted to understand what happens inside a RAG system, so I built the search part without a search library (the models are pretrained) and measured each method on the same questions.

**Status:** search and answers with citations are built and measured.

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

*Text: the answer is in the slide's text (11 questions). Picture: the answer is only visible in the picture (11 questions). Measured without the quarter boost described below.*

**Pictures did not beat text at finding the right page.** I expected them to win on charts. But a chart page still has a title, like "Run-Rate Revenue", and it seems enough to find it. The number itself is missing from the text, so I expect pictures to matter more in the next step, when an LLM has to read the answer.


## Results: answers (the full RAG pipeline)

A small model (router) picks the handbook, the slides or both. The best 5 chunks or slides retrieved by ColBERT approach go to an LLM, which answers in short claims and names the source of each one. A second model (judge) checks the answers. 102 test questions:

| | Correct answers |
|---|---|
| Handbook | 58 of 71 |
| Slides | 17 of 22 |
| No answer in the documents (it should say so) | 9 of 9 |
| **All** | **84 of 102** |

93% of the citations support their claim.

**Most mistakes start in the search.** When search found everything the LLM needed, 74 of 80 answers were correct. When something was missing, 1 of 13 was. Then the LLM mostly said it could not find the answer.

**Naming the quarter helps the slide search.** The five slide decks used for this project look almost the same, so the search sometimes picked slides from the wrong quarter. Now a simple rule reads the quarter and the year from the question, and gives those decks a boost. Other decks can still win, because an answer is sometimes in a later deck (I do RRF with the full search). This took the slides from 15 to 17 correct out of 22, which is a small difference on a small test. Citations got a bit worse: before the boost, 97% supported their claim.

The rule only knows fixed ways of writing, like "Q2 FY27" or "second quarter", and not "last quarter". A better way would be to let a small LLM read the quarter from the question, for future improvements.

**Always searching both sources did not help.** I expected fewer mistakes when removing the router and giving the LLM the top 5 handbook chunks and the top 3 slides every time. However, the result was the same, for almost twice the tokens:

| | Correct | Mistakes where search missed something | Input tokens per question |
|---|---|---|---|
| Choose the source first | 82 of 102 | 13 of 20 | 2,566 |
| Always search both | 82 of 102 | 13 of 20 | 4,738 |

*I measured both rows before I added the quarter boost.*

**I checked the judge too.** On 40 answers, it first marked many good ones as wrong, because it wanted every detail of my reference answer. I rewrote its rule and labelled 20 new answers before it saw them. We agreed on all 20 about whether the answer was correct.

## What these numbers don't prove

- 71 questions is a small test. ColBERT beat semantic search on 6 questions and lost on 3, which could be chance. Hybrid lost to semantic search on 6 and won on 3, so that gap is not certain either.
- 22 slide questions is even smaller: one question changes a column of 11 by 0.09. Pictures and text also use different models, so this compares two whole approaches.
- The paraphrased questions avoid the page's own words on purpose. That is hard on BM25, and it pulls hybrid down too.
- The questions were drafted with an LLM. A script checked that each supporting quote is in the cited section.
- For 2 of the 71 questions, no method finds the right section in its top 5. One is *"Do we name the person who caused an outage?"*. The answer is on a page about "blameless incident reviews", which never uses the word "outage".
- The judge is a model, not a person. Of the 20 new answers I checked, 5 were refusals that need no judge, and only 1 of the other 15 was wrong. So I have not seen it handle many mistakes. It also comes from Google, like the model that writes the answers.

## Run it

```bash
uv sync
uv run python -m src.load                                    # download and split the pages
docker compose up -d && uv run python -m src.weaviate_store  # only for the Weaviate rows
uv run python -m src.eval.run --method hybrid                # scores on the tuning questions

# Answers need a free Google key, see .env.example
uv run --env-file .env python -m src.answer "How long is parental leave?"
```

Each search method is one short file in [src/](src/). The scores for every question are in [results/](results/).

## Models I used

| Used for | Model |
|---|---|
| Semantic search (bi-encoder) | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Reranking (cross-encoder) | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |
| ColBERT on text | [answerai-colbert-small-v1](https://huggingface.co/answerdotai/answerai-colbert-small-v1) |
| ColBERT on slide pictures | [colmodernvbert](https://huggingface.co/ModernVBERT/colmodernvbert) |
| Writing the answers | Gemini 3.5 Flash-Lite, free plan |
| Choosing the source, judging the answers | Gemini Decision 2, free plan |

The first three models run on my laptop. The picture model needs a GPU, so [this notebook](notebooks/encode_slides_colab.ipynb) runs it on Colab. It encodes the slides and also the slide questions, because a question and a page can only be compared if the same model encoded both. The search itself runs on my laptop.

## Next

- [ ] Make the search available to other AI tools through MCP

## Data and license

The handbook is published by GitLab under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The slides are copyright GitLab Inc. Neither is stored here: a script downloads both. This project is not affiliated with GitLab.
