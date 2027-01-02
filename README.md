# rag-under-the-hood

I wanted to understand what happens inside a RAG system, so I built the search part without a search library (the models are pretrained) and measured each method on the same questions.

**Topics:** `RAG` · `BM25` · `semantic search` · `hybrid search` · `reciprocal rank fusion` · `ColBERT` · `MaxSim` · `reranking` · `cross-encoder` · `Weaviate` · `visual document search` · `LLM router` · `answers with citations` · `LLM as judge` · `Cohen's kappa` · `MCP`

**Data:** 52 pages of the [GitLab handbook](https://handbook.gitlab.com), split by heading into 1,106 chunks, and 5 of GitLab's quarterly [investor slide decks](https://ir.gitlab.com) (169 pages).

**Design decisions:** for the detailed design decisions I made, see [DECISIONS.md](DECISIONS.md).

## How it works

```mermaid
flowchart TD
    subgraph prepare["Prepared once"]
        H["52 handbook .md pages"] --> C["1,106 chunks"] --> TV["Text vectors<br/>one per token"]
        S["5 slide .pdf decks"] --> P["169 pages as pictures"] --> IV["Picture vectors<br/>one per image patch"]
    end

    Q["Question"] --> R{"Router (Decision model)"}
    R -->|"handbook or both"| TS["Search the text<br/>ColBERT + MaxSim"]
    R -->|"slides or both"| IS["Search the pictures<br/>ColBERT + MaxSim +  boost by keyword"]
    TV --> TS
    IV --> IS
    TS -->|"5 chunks"| L["LLM writes the answer"]
    IS -->|"5 slides, or 3 if both"| L
    L --> A["Short claims, each with its source"]
    A -.->|"only to measure"| J["Judge (Decision model)"]

    D["Claude Desktop"] -->|"MCP"| TS
    D -->|"MCP"| IS
```

The router searches both sources when it is less than 70% sure. BM25, semantic, hybrid, the cross-encoder and Weaviate are not in the picture: I built them to compare, and then chose ColBERT.

## Results: handbook (.md files)

Evaluated with 71 [test questions](eval/questions.jsonl) see [results/](results/):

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

*Recall@5: how much of what I needed is in the first 5 results. MRR: how high the first correct result is (1 = always first). No Precision because most of my questions have only one relevant section.* 

Recall@5 by type of question:

| | Exact terms (23) | Paraphrased (34) | Several sections* (14) |
|---|---|---|---|
| BM25 | 0.957 | 0.412 | 0.786 |
| Semantic | 0.870 | 0.853 | 0.893 |
| Hybrid | 0.957 | 0.765 | 0.821 |
| ColBERT | 1.000 | 0.853 | 0.893 |

**handbook test questions that need multiple sections of the handbook to answer them fully*

## What I found

**1. Hybrid search did not beat semantic search.** I used BETA=0.5 (both lists count equally), and since the BM25 is inferior to semantic based on the results, the hybrid is worse than semantic. A good example is the question:
> *"A candidate mentions that they are pregnant. What should I do?"*
> The page says "protected class" and "pregnancy status", but never "pregnant". Semantic search puts it 1st, BM25 does not have it in its top 20, and hybrid drops it to 8th.

**2. BM25 is still useful for exact names.** For a question about the label `automation:due-date-override`, BM25 puts the right section 1st and semantic search 10th.

**3. Reranking repairs the hybrid list.** Both rerankers move the pregnancy example back to 1st. ColBERT reranking improved recall on 6 questions and made none worse. The cross-encoder has the best MRR but takes over 2 seconds.

**4. The way you combine the lists matters.** Weaviate's relative score fusion looks at the scores, not only the ranks. It had better recall than my hybrid on 5 questions and worse on none. With ranked fusion (RRF), the same idea as mine, Weaviate scored about the same as my version.

**My choice here is ColBERT alone:** the best recall, in under 0.1 seconds. The drawback is storage since it takes 30 MB for the vectors instead of 1.7 MB.

## Results: slides (.pdf files, likely converted from PowerPoint)

From the slides I prepared 22 test questions. 11 of them were from the pictures (like a chart) and the other 11 were from the text. So I explored whether it is better to search a slide as a picture, or to take its text out and search that.

| Method | Recall@5, text* | Recall@5, picture | MRR, text | MRR, picture* |
|---|---|---|---|---|
| Text: BM25 | 0.818 | 0.545 | 0.677 | 0.580 |
| Text: semantic | 0.727 | 0.636 | 0.661 | 0.576 |
| Text: hybrid | 0.727 | 0.818 | 0.682 | 0.653 |
| Text: ColBERT | 0.727 | 0.727 | 0.742 | 0.552 |
| **Pictures: ColBERT on image patches** | 0.727 | 0.818 | 0.619 | 0.591 |

**Text: the answer is in the slide's text (11 questions).* **Picture: the answer is only visible in the picture (11 questions). Measured without the quarter boost described below.*

**Interestingly, pictures did not beat text at finding the right page.** I expected them to win on questions from pictures. I think it is because a chart page still has a title, like "Run-Rate Revenue", and it seems enough to find it. 
Regardless, the number itself is missing from the text, so the LLM needs the picture to read the answer. In the full pipeline below, it got 9 of the 11 picture questions right.


## Results: answers (the full RAG pipeline)

A small model (router) picks the handbook, the slides or both. The best 5 chunks or slides retrieved by ColBERT approach go to an LLM, which answers in short claims and names the source of each one. A second model (judge) checks the answers. 102 test questions:

| | Correct answers |
|---|---|
| Handbook | 58 of 71 |
| Slides | 17 of 22 |
| No answer in the documents (it should say so) | 9 of 9 |
| **All** | **84 of 102** |

94% of the citations support their claim. The other 6% name the right source, but the sentence says a bit more or less than the source does.

**Most mistakes start in the search.** When search found everything the LLM needed, 74 of 80 answers were correct. When something was missing, 1 of 13 was. Then the LLM mostly said it could not find the answer.

**Naming the quarter helps the slide search.** The five slide decks talk about fiscal year and quarters and look almost the same on higher level, so the search sometimes picked slides from the wrong quarter. Now a simple regex rule reads the quarter and the year from the question (if possible), and gives those matching decks a boost. Other decks can still win, because an answer is sometimes in a later deck (I do RRF with the full search). This took the slides from 15 to 17 correct out of 22, which is a small difference on a small test. Citations got a bit worse: before the boost, 97% supported their claim.

The rule only knows fixed ways of writing, like "Q2 FY27" or "second quarter", and not "last quarter". A better way would be to let a small LLM read the quarter from the question, for future improvements.

**The LLM has to know which id belongs to which slide.** First it got all ids in one line, and it once gave the right answer with the wrong slide id. Then I put each id right before its picture, but an id between two pictures can belong to either one, and another question got the wrong id. Now each picture is between `<slide id="...">` and `</slide>`, and no answer names a wrong slide. I found these mistakes in the test questions, so this needs new questions to be sure.

**Always searching both sources did not help.** I expected fewer mistakes when removing the router and giving the LLM the top 5 handbook chunks and the top 3 slides every time. However, the result was the same, for almost twice the tokens:

| | Correct | Mistakes where search missed something | Input tokens per question |
|---|---|---|---|
| Choose the source first | 82 of 102 | 13 of 20 | 2,566 |
| Always search both | 82 of 102 | 13 of 20 | 4,738 |

*I measured both rows before the quarter boost and the change of the slide ids.*

**I checked the judge too.** On 40 answers, it first marked many good ones as wrong, because it wanted every detail of my reference answer. I rewrote its rule and labelled 20 new answers before it saw them. We agreed on all 20 about whether the answer was correct. On whether the citations support the answer, we agreed on 14 of 15. In the other question ("When may an incident review be closed?"), the handbook lists four conditions that must all be met. The LLM split them into four claims. The judge probably rejected them because it evaluated each claim one by one, and I accepted them together. This example shows the real citation score may be a bit higher than 94%. I labelled these answers before the quarter boost and the change of the slide ids.


## Caution with interpretation

- This is a small-scale project with limited data and questions.
- 71 questions is a small test. ColBERT beat semantic search on 6 questions and lost on 3, which could be chance. Hybrid lost to semantic search on 6 and won on 3, so that gap is not certain either.
- 22 slide questions is even smaller. One question changes a column of 11 by 0.09. Also [here](#results-slides-pdf-files-likely-converted-from-powerpoint), pictures and text use different models, so it compares two whole approaches.
- The paraphrased questions avoid the page's own words on purpose. That is hard on BM25, and it pulls hybrid down too.
- The questions were drafted with an LLM (Claude Opus 5.6 Medium), briefly verified by me. A script checked that each supporting quote is in the cited section.
- The judge is another model, not a person. Of the 20 new answers I checked, 5 were refusals (answer LLM saying couldn't find info from the documents) that need no judge, and only 1 of the other 15 was wrong. So I have not seen it handle many mistakes. It also comes from Google, like the model that writes the answers, so it may have similar biases.

## Run it

```bash
uv sync
uv run python -m src.load  # download and split the pages

# Ask a question. This needs a free Google key: copy .env.example to .env and fill it in
uv run --env-file .env python -m src.answer "How long is parental leave?"

# Evaluate only the search: does it find the right sections? No LLM needed
uv run python -m src.eval.run --method colbert --split test               # handbook
uv run python -m src.eval.run --method slides_image_quarter --split test  # slides

# Evaluate everything: router, search, answers and citations
uv run --env-file .env python -m src.eval.run_answers --split test
```

Leave out `--split test` to use the tuning (dev) questions. The free plan has a daily limit: if the last command stops, run it again and it continues.

**The slides need one extra step:** run [the notebook](notebooks/encode_slides_colab.ipynb) on Colab and put its files in `data/cache/slides/`. Without them, only the handbook works.

### Use it in Claude Desktop

[src/mcp_server.py](src/mcp_server.py) gives the search to other AI tools through MCP. It has two tools: `search_documents` finds the best text or slides, and `read_section` reads a whole handbook section. Claude picks the source and writes the answer, so this needs no Google key.

Add this in Settings > Desktop App > Extensions > Edit Config. This is for Windows with the project in WSL, which is how I run it:

```json
{
  "mcpServers": {
    "gitlab-documents": {
      "command": "wsl.exe",
      "args": ["-d", "Ubuntu", "--exec", "/path/to/uv", "--directory", "/path/to/rag-under-the-hood",
               "run", "python", "-m", "src.mcp_server"]
    }
  }
}
```

I asked it *"How did revenue grow in Q2 FY27?"*. It answered 21%, to $286M, and named the right slide. I only tried it, I did not measure its answers.

### Where to look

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

The first three models run on my laptop. For the picture encoder I use Colab GPU to encode the slides and slide related questions once using [this notebook](notebooks/encode_slides_colab.ipynb). It encodes the questions too, because a question and a page can only be compared if the same model encoded both. But the search itself runs on CPU.

## Data and license

The handbook is published by GitLab under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The slides are copyright GitLab Inc. Neither is stored here: a script downloads both.