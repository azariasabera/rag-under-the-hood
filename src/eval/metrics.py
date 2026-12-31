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


def cohens_kappa(mine: list[bool], judge: list[bool]) -> float:
    """How well the judge agrees with me, after removing the agreement we would get by luck.
    mine and judge: True or False for the same answers, in the same order.

    1 is perfect, 0 is no better than luck, below 0 is worse than luck.
        kappa = (agreement - luck) / (1 - luck)

    Example with 10 answers:
                          judge: True   judge: False
        me: True               6              1
        me: False              1              2

        agreement  = (6 + 2) / 10 = 0.8
        I say True 7 of 10 times, the judge too. If we both just guessed that often:
        both True  = 0.7 * 0.7 = 0.49
        both False = 0.3 * 0.3 = 0.09
        luck       = 0.49 + 0.09 = 0.58
        kappa      = (0.8 - 0.58) / (1 - 0.58) = 0.52

    If luck is 1 (we both always say the same word) it would be 1.
    """
    agreement = len([i for (i, j) in zip(mine, judge) if i==j])/len(mine)
    both_true = len([i for i in mine if i])*len([i for i in judge if i])/len(mine)**2
    both_false = len([i for i in mine if not i])*len([i for i in judge if not i])/len(mine)**2
    luck = both_true + both_false
    kappa = (agreement-luck)/(1-luck) if luck<1.0 else 1.0
    return kappa
