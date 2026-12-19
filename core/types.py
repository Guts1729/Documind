from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    passage_id: str
    file_name: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    passage: Passage
    score: float
    rank: int
    method: str
    excerpt: str | None = None
