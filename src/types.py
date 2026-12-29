"""The two small things every part of the project passes around."""

from dataclasses import dataclass


@dataclass
class Chunk:
    id: str       # page path + "#" + chunk number, e.g. "finance/expenses.md#12"
    doc: str      # page path, e.g. "finance/expenses.md"
    section: str  # heading the text sits under. The test questions point to this
    text: str     # what we search in: heading path on top, then the text


@dataclass
class Hit:
    id: str       # chunk id, or "deck#page" for slides
    score: float
    rank: int     # starts at 1
