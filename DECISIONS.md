# Project record: what I tried, what happened, what I decided

## Main highlights

1. **Hybrid search did not win.** ColBERT alone did. → [2](#2-search-in-the-handbook)
2. **Pictures of slides are not better for finding a page, but you need them to read a chart.** → [3](#3-search-in-the-slides)
3. **Free API limits changed my design:** one text LLM and one decision model. → [5](#5-choosing-llms-with-free-limits)
4. **The router got better when I used its probabilities.** → [6](#6-the-router)
5. **My judge was wrong, and only my own labels showed it.** → [8](#8-can-i-trust-the-judge)
6. **Most mistakes start in the search.** With all sources found, 74 of 80 answers are correct. Without them, 1 of 13. → [9](#9-errors-worth-showing)
7. **An answer can look well sourced and still be wrong.** → [9](#9-errors-worth-showing)

*(not saved)* means: I saw this number, but there is no results file for it.

---

## 1. Data, chunks and questions

| Decision | Why |
|---|---|
| 52 GitLab handbook pages and 5 investor slide decks (169 pages) | Public, realistic, and two very different kinds of documents |
| Questions use only 35 of the 52 pages | The other 17 give the search a chance to be wrong |
| Split at headings, at most 350 tokens, 50 overlap | A chunk stays about one topic. 837 of 942 sections fit in one chunk |
| Page title and headings on top of each chunk | A small chunk is unclear without them |
| 142 questions instead of 60 | With 60, only 17 were left to compare search methods |
| Mark the relevant **section**, not the chunk | The labels stay valid if I change the chunk size |
| 12 questions without an answer | To test if the LLM makes things up |

An LLM (Claude Opus 5.6 medium) drafted the questions.

**Limitations:** big tables can be split and lose their column names, the overlap can start in the middle of a sentence, and some chunks are tiny.
Three other chunking methods are explained in `src/chunk.py`.

## 2. Search in the handbook

I expected hybrid search to win, because that is the usual advice. On 71 test questions it did not:

| Method | Recall@5 | MRR | Time |
|---|---|---|---|
| BM25 | 0.662 | 0.567 | 37 ms |
| Semantic | 0.866 | 0.736 | 40 ms |
| Hybrid (RRF) | 0.838 | 0.680 | 101 ms |
| **ColBERT alone** | **0.908** | 0.793 | 96 ms |
| Hybrid, reranked by ColBERT | 0.908 | 0.791 | 152 ms |
| Hybrid, reranked by cross-encoder | 0.887 | **0.811** | 2,291 ms |

**Why hybrid lost:** RRF (K=60) prefers chunks that are in both lists. For *"A candidate mentions that they are pregnant"*, semantic search had
the right chunk 1st, but BM25 didn't have it at all. It scored 0.0082. A chunk that is 10th in both lists gets 0.0143.

**Decision: ColBERT alone.** Best recall, under 0.1 s, and simpler than hybrid + reranker. The price: 30 MB of vectors instead of 1.7 MB, and
it gets slower with more chunks. For millions of chunks I would choose something else.

**Also tried**

- **RRF weight (`BETA`), on dev:** from 0.5 to 1.0, recall fell from 0.920 to 0.879 and MRR rose from 0.720 to 0.786. I kept 0.5: the LLM reads all
  5 chunks, so recall matters more.
- **BM25 `K1` and `B`:** standard values (1.5 and 0.75), not tuned.
- **Check against libraries:** my BM25 gives the same scores as `bm25s`. On dev, Weaviate finds the same top 20 as my BM25 and my vector search.
- **Weaviate's relative score fusion** had better recall than my rank fusion (0.894 against 0.838).
- **No Precision@5:** most questions have one relevant section, so even a perfect search gets about 0.20.
- **ColBERT reads only 300 tokens by default.** That would have cut 187 of the 1,106 chunks without a warning. I raised it to 512.

## 3. Search in the slides

**Question:** search a slide as a picture, or search its text?

| 22 test questions | Recall@5 | MRR |
|---|---|---|
| Pictures | 0.773 | 0.605 |
| Text, hybrid | 0.773 | 0.668 |

Text does well because a chart page still has a title, like "Run-Rate Revenue". Over all 30 slide questions, the right page is in the top 3 for
22 (pictures) and 20 (text). Almost a tie.

**Decision: search with pictures, and give the LLM the picture.** The text does not contain the numbers in a chart. The LLM did read
"$1,057 million" from a picture. For finding pages only, text would be the simpler choice.

**Setup:** the picture model needs a GPU, so I encoded the slides once on Colab, saving after each deck. Searching runs on my laptop.

**The hard part is the quarter:** the five decks have almost the same slides. See [10](#10-the-wrong-quarter).

## 4. Answers with citations

**Answer format:** the LLM returns a list of claims, each with its sources, so every citation can be checked. If the retrieved documents don't contain the
answer, it must say so.

**Number of sources:** 5 chunks, 5 slides, or 5 chunks + 3 slides when both are searched. I started with 3, but 5 raised handbook recall on dev
from 0.84 *(not saved)* to 0.91. The extra tokens are cheap, because my limit is on requests. Not measured: whether 5 sources distract the LLM
more than 3.

**Saved replies:** every LLM reply is saved on disk based on the request. So the same request is never sent twice.

## 5. Choosing LLMs with free limits

**Requests were the problem, not tokens.** The answer model (Gemini 3.5 Flash-Lite) allows 15 requests per minute, 500 per day, and 250,000 tokens per minute. When I hit
the limit, I had used 18 of 15 requests and only 4% of the tokens.

**Finding a judge:**

| Tried | Result |
|---|---|
| Gemma 4 31B | 14,400 requests per day on paper, but 8 of 9 tries failed, and later 8 of 11 |
| Groq | A website said 1,000 requests per day, my account said 100. About 400 judge calls would take 4 days |
| Gemini 3.1 Flash-Lite | Worked, and rejected 6 of 6 wrong cases. But same family as the answer model |
| **Gemini Decision 2** | My idea: a **decision model**. 9 of 9 judge cases, 37 of 37 router questions on dev. 10,000 requests per day |

**Decision:**

| Job | Model | Why |
|---|---|---|
| Write the answer | Gemini 3.5 Flash-Lite | Reads pictures, and 142 answers fit in one day quota |
| Router and judge | Gemini Decision 2 | Both jobs are "pick one option", and it gives a probability for each |

**Drawbacks:** a decision model gives no reasons, so I read the wrong and unsure cases myself. It is also from Google, so it may share blind spots
with the answer model. And it needs its own small client (`decision_llm.py`).

## 6. The router

It picks handbook, slides or both.

| Right source searched | Dev (37) | Test (93) |
|---|---|---|
| 1. Text LLM (returns "handbook", "slides", or "both") | 37 | 91 |
| 2. Decision model (returns probability of each option) | 36 | 89 |
| 3. **Decision model or "both" if each option has <0.7** | **37** | **93** |

**Do I need a router?** I compared it with always searching both (before the quarter keyword boost):

| | Router, dev | Always both, dev | Router, test | Always both, test |
|---|---|---|---|---|
| Correct | 33 of 40 | 33 of 40 | 82 of 102 | 82 of 102 |
| Mistakes from the retrieval | 4 of 7 | 5 of 7 | 13 of 20 | 13 of 20 |
| Citation precision | 0.985 | 0.986 | 0.966 | 0.962 |
| Tokens in | **2,559** | 4,738 | **2,566** | 4,738 |
| Requests | 2 | **1** | 2 | **1** |
| LLM time (median) | 2.4 s | 2.3 s | 1.3 s | 2.1 s |

**Decision: search both when the router is less than 0.7 sure.** I had already seen the test results when I chose 0.7, so 93 of 93 is optimistic.

**Decision: keep the router.** Same quality for 46% fewer tokens, and handbook questions don't need the 1 GB picture model. I had planned to remove
it after a tie, but that was when it used the same daily limit as the answers. The price is one more part to explain.

## 7. The judge

It checks two things: does the source support the claim, and does the answer agree with my reference answer?

- **Code decides the easy cases.** A source we never sent counts as wrong. For a question without an answer, refusing is right.
- **I tested it with wrong answers on purpose**, because a judge that always says yes looks fine too. Wrong amount, wrong country, wrong slide,
  missing part: it rejected all of them.

First scores on dev (40 questions): citation precision 0.985 (64 of 65), coverage 0.984 (63 of 64 claims), 3 of 3 refusals right.

## 8. Can I trust the judge?

**At first it said 29 of 40 correct. I labelled the same answers and found 37.**

Example: *"How long is an ESPP Offering Period?"* The LLM said "24 months", which is right. My reference also mentions four Purchase Periods, so the
judge said no. It wanted everything in my reference, not only what was asked.

| Rule for the judge (added on top of the prompts) | Judge says correct (I say 37) | Agreement | Kappa |
|---|---|---|---|
| "Say no if an important fact is missing" | 29 | 80% | 0.35 |
| The above, plus "the reference may contain more than was asked" | 30 | 82.5% | 0.39 |
| **Rewritten: start from the question, use the reference to check facts** | **33** | **90%** | **0.55** |

**Decision: use the rewritten rule.** Then I labelled 20 new test answers before the judge saw them, and we agreed on all 20 about whether the answer was correct.


## 9. Errors worth showing

**q109, a wrong answer with a convincing source.** *"What full-year fiscal 2027 revenue did GitLab forecast in its Q1 FY27 presentation?"*
Right is $1,112 to $1,118 million, the LLM said $1,099 to $1,118 million. Search failed to retrieve the right slide and found the one from a quarter earlier.
The LLM used that old number and cited a Q1 slide without any forecast. The judge caught it.

**q065, a good refusal.** *"My boss asked me to put their dinner on my expense report."* Search failed to retrieve the necessary section, so refusing was right.

**q080, every citation is right and the answer is wrong.** *"May I hand a voucher to a public servant as a thank-you for watching our demo?"*
The answer is no, but search missed that section. The LLM found the general gift limits and said up to $20 is fine. Here the LLM is right based on the sources, but wrong for the question. The judge caught it. This is why I separate the two checks: supported and correct. Supported=does the source say so? Correct=does the answer match my reference answer?

### Where do the mistakes come from?

First full test run, before the quarter boost (`results/answers_router_test_no_quarter.json`):

| | Correct |
|---|---|
| Handbook | 58 of 71 |
| Slides | 15 of 22 |
| No answer in the documents | 9 of 9 |
| **All** | **82 of 102** |

Citation precision 0.966, coverage 0.964. Per question: 2 requests, about 2,570 tokens in, 99 out, 1.3 s of LLM time.

| Search found | Questions | Correct |
|---|---|---|
| Everything | 79 | **72 (91%)** |
| Not everything | 14 | **1** |

This shows that if the search does not find the right sources, the LLM almost always fails.

## 10. The wrong quarter

**Problem:** the five decks I used for this project are all related to financial matters. And since the contents are related the search mixes up the quarters (and fiscal years).

**Solution**:

1. `find_decks()` reads the quarter and year from the question with a regex. It returns the matching decks, and the question without the quarter and year.
2. `search()` searches all pages once with that shorter question, and ranks them twice: among all pages, and among only the pages of the matching decks. Then score = 1 / rank among all pages + 1 / rank among the boosted pages.

**Decision: boost those decks, but don't filter out the others**, because the answer can be in another deck even if the regex finds the keywords for semantic reasons. Correct slide answers on test went from 15 to 17 of 22.

## 11. Which id belongs to which slide?

I noticed the LLM confuses the order of images and their ids I give it with the prompt. I tried three ways to show the ids to the LLM:

1. All ids in one line, then all pictures. Then tell it that they are arranged in order. But here the LLM has to count.
2. The id before each picture. Since I am sending as ID->Slide->ID->Slide..., it can confuse if it is an ID is for the slide before or after it.
3. Tags around each picture: `<slide id="A">`, picture, `</slide>`. The text chunks already have this form.

**Decision: the tags.** No answer on test names a wrong slide now. I found the problem in test questions, so this needs new questions to be sure.
