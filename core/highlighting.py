from __future__ import annotations

import html
import re
from typing import Any


_TOKEN = re.compile(r"[\w'-]+", re.UNICODE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_FIELD = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _/().#-]{1,38}?)\s*[:=]\s*(.{2,240}?)\s*$")


def split_sentences(text: str) -> list[str]:
    """Split extracted page text while preserving useful sentence boundaries."""
    normalized = re.sub(r"[ \t]+", " ", text)
    parts = [re.sub(r"\s+", " ", part).strip() for part in _SENTENCE_BREAK.split(normalized)]
    parts = [part for part in parts if part]
    substantial = [part for part in parts if len(_TOKEN.findall(part)) >= 5]
    return substantial or parts


def _encoded_scores(query: str, candidates: list[str], model: Any):
    query_vector = model.encode_query(
        [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
    )
    candidate_vectors = model.encode_document(
        candidates, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False, batch_size=64,
    )
    return candidate_vectors @ query_vector[0]


def relevant_excerpt(text: str, query: str, model: Any) -> str:
    """Select the most question-relevant complete sentence from a retrieved passage."""
    sentences = split_sentences(text)
    if not sentences:
        return re.sub(r"\s+", " ", text).strip()
    if len(sentences) == 1 or not query.strip():
        return sentences[0]
    try:
        scores = _encoded_scores(query, sentences, model)
        return sentences[int(scores.argmax())]
    except Exception:
        query_terms = {token.casefold() for token in _TOKEN.findall(query) if len(token) > 2}
        return max(
            sentences,
            key=lambda sentence: len(query_terms & {token.casefold() for token in _TOKEN.findall(sentence)}),
        )


def relevant_fields(text: str, query: str, model: Any, limit: int = 3) -> list[tuple[str, str]]:
    """Find labeled key/value lines that are semantically related to the query."""
    fields: list[tuple[str, str]] = []
    acronyms = [token for token in _TOKEN.findall(query) if len(token) > 1 and token.isupper()]
    for acronym in acronyms:
        before = re.compile(
            rf"\b((?:[A-Z][A-Za-z0-9/-]*\s+){{{len(acronym) - 1}}}[A-Z][A-Za-z0-9/-]*)\s*[\(\[]\s*{re.escape(acronym)}\s*[\)\]]"
        )
        after = re.compile(rf"\b{re.escape(acronym)}\s*[\(\[]([^\)\]]{{3,100}})[\)\]]")
        match = before.search(text)
        value = match.group(1).strip() if match else None
        if match:
            initials = "".join(word[0] for word in value.split() if word)
            if initials.casefold() != acronym.casefold():
                value = None
        if value is None:
            match = after.search(text)
            value = match.group(1).strip() if match else None
        if value:
            field = (acronym, value)
            if field not in fields:
                fields.append(field)
    for line in text.splitlines():
        match = _FIELD.match(line)
        if match:
            label, value = (part.strip() for part in match.groups())
            if label and value:
                fields.append((label, value))
    if not fields or not query.strip():
        return []

    try:
        candidates = [f"{label}: {value}" for label, value in fields]
        scores = _encoded_scores(query, candidates, model)
        order = scores.argsort()[::-1]
        return [fields[int(index)] for index in order[:limit] if scores[index] >= 0.2]
    except Exception:
        query_terms = {token.casefold() for token in _TOKEN.findall(query) if len(token) > 2}
        ranked = [
            field for field in fields
            if query_terms & {token.casefold() for token in _TOKEN.findall(" ".join(field))}
        ]
        return ranked[:limit]


def highlight_query_terms(text: str, query: str) -> str:
    """Return HTML-safe text with literal query terms marked for display."""
    terms = sorted({token for token in _TOKEN.findall(query) if len(token) > 1}, key=len, reverse=True)
    if not terms:
        return html.escape(text)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(term) for term in terms) + r")(?!\w)", re.IGNORECASE)
    chunks: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        chunks.append(html.escape(text[cursor:match.start()]))
        chunks.append(f'<mark class="dm-query-hit">{html.escape(match.group(0))}</mark>')
        cursor = match.end()
    chunks.append(html.escape(text[cursor:]))
    return "".join(chunks)


def highlight_relevant_text(text: str, excerpt: str, query: str) -> str:
    """Highlight the full retrieved answer sentence inside a source passage."""
    excerpt_words = excerpt.strip().split()
    if not excerpt_words:
        return highlight_query_terms(text, query)
    phrase = re.compile(r"\s+".join(re.escape(word) for word in excerpt_words), re.IGNORECASE)
    matches = list(phrase.finditer(text))
    if not matches:
        return highlight_query_terms(text, query)
    chunks: list[str] = []
    cursor = 0
    for match in matches:
        chunks.append(html.escape(text[cursor:match.start()]))
        marked = highlight_query_terms(match.group(0), query)
        chunks.append(f'<mark class="dm-relevant-sentence">{marked}</mark>')
        cursor = match.end()
    chunks.append(html.escape(text[cursor:]))
    return "".join(chunks)
