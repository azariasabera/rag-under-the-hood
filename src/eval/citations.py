"""
Two numbers that say if we can trust the citations in the answers.

I intentionally made the LLM's answer to be a list of claims, and every claim names its sources.
The judge looks at each source and says if it supports the claim: True or False. 

Citation precision tells how many of the citations are right.
    citations that support their claim / all citations

Citation coverage tells how many of the claims are backed up.
    claims with at least one supporting citation / all claims

Example with 4 claims:
    claim                         judge's verdicts
    "Leave is 16 weeks."          [True, True]      2 sources, both support it
    "It is fully paid."           [True, False]     2 sources, only the first supports it
    "You must tell your boss."    [False]           1 source, and it says something else
    "You can split it."           []                no source at all

    5 citations, 3 are right      precision = 3 / 5 = 0.6
    4 claims, 2 are backed up     coverage  = 2 / 4 = 0.5

I put the claims of all answers in one list, so a long answer counts more than a short one.
"""


def citation_precision(claims: list[list[bool]]) -> float:
    """claims: for each claim, the judge's verdict on each of its citations."""
    total_claims, correct_claims = 0, 0
    for claim in claims:
        for c in claim:
            total_claims+=1
            if c: correct_claims+=1
    return correct_claims/total_claims if total_claims>0 else 0.0
    # compact: 
    # verdicts = [v for claim in claims for v in claim]
    # return sum(verdicts) / len(verdicts) if verdicts else 0.0

def citation_coverage(claims: list[list[bool]]) -> float:
    """claims: for each claim, the judge's verdict on each of its citations."""
    total_claims = len(claims)
    backed_claims = 0
    for claim in claims:
        if any(claim): backed_claims+=1
    return backed_claims/total_claims if total_claims>0 else 0.0
    # compact: 
    # return sum(any(claim) for claim in claims) / len(claims) if claims else 0.0
