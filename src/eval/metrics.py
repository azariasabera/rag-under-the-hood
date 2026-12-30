"""
Two numbers that say how good a search is, for one question.

Recall@k tells how much of what we need is in the first k results.
    relevant sections found in the first k / all relevant sections

Reciprocal rank (RR) tells how high is the first good result.
    1 / position of the first relevant section   (0 if there is none)
    The average over all questions is called MRR.

A section is written as (page, heading), e.g. ("finance/expenses.md", "Hotels").
Two results can come from the same section. It still counts only once.

I don't use precision because my annotation normally adds only one relevant section per question,
so precision is either 0 or 1 and doesn't tell much. Recall and RR are more informative.
"""

Section = tuple[str, str]


def recall_at_k(found: list[Section], relevant: set[Section], k: int) -> float:
    """found: the section of each result, best first. relevant: the sections we hoped to find."""
    found_set = set(found[:k])  # only the first k results count
    return len(found_set & relevant) / len(relevant)


def reciprocal_rank(found: list[Section], relevant: set[Section]) -> float:
    """found: the section of each result, best first. relevant: the sections we hoped to find."""
    for i, section in enumerate(found, start=1):
        if section in relevant:
            return 1 / i
    return 0
