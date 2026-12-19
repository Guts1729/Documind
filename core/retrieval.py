from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.definitions import definition_patterns, evidence_sentences, study_term, term_pattern
from core.types import Passage, SearchResult

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


_BM25_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text consistently for BM25 with case folding and punctuation removal."""
    if not text:
        return []
    return _BM25_TOKEN.findall(text.casefold())


@dataclass
class SemanticIndex:
    index: faiss.IndexFlatIP
    passages: list[Passage]
    model: SentenceTransformer


@dataclass
class BM25Index:
    bm25: BM25Okapi
    passages: list[Passage]
    k1: float
    b: float


def build_semantic_index(passages: list[Passage], model: SentenceTransformer) -> SemanticIndex:
    if not passages:
        raise ValueError("Index at least one passage first")
    vectors = model.encode_document(
        [passage.text for passage in passages],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return SemanticIndex(index=index, passages=passages, model=model)


def semantic_search(
    store: SemanticIndex,
    query: str,
    k: int = 5,
    *,
    lexical_index=None,
    definition_aware: bool = True,
) -> list[SearchResult]:
    query = query.strip()
    if not query:
        return []
    query_vector = store.model.encode_query(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
    candidate_count = min(max(k * 6, 40), len(store.passages))
    chunk_scores, positions = store.index.search(query_vector, candidate_count)
    candidates = [
        (float(score), int(position), store.passages[int(position)])
        for score, position in zip(chunk_scores[0], positions[0])
        if position >= 0
    ]
    lexical_scores = {}
    if lexical_index is not None:
        vectorizer, matrix = lexical_index
        lexical_scores = cosine_similarity(vectorizer.transform([study_term(query) or query]), matrix)[0]
        seen = {position for _, position, _ in candidates}
        extra = [int(pos) for pos in np.argsort(-lexical_scores, kind="stable")[:2 * k]
                 if lexical_scores[pos] > 0 and pos not in seen]
        if extra:
            dense_vectors = store.index.reconstruct_batch(np.asarray(extra, dtype=np.int64))
            candidates.extend((float(score), pos, store.passages[pos])
                              for score, pos in zip(dense_vectors @ query_vector[0], extra))

    patterns = definition_patterns(query) if definition_aware else []
    term = study_term(query) if definition_aware else None
    target = re.compile(term_pattern(term), re.I) if term else None
    # Recall definitions even when long surrounding paragraphs bury them outside FAISS's top-k.
    if patterns:
        seen = {position for _, position, _ in candidates}
        definition_positions = [position for position, passage in enumerate(store.passages)
                                if position not in seen and any(pattern.search(passage.text) for pattern in patterns)]
        if definition_positions:
            vectors = store.index.reconstruct_batch(np.asarray(definition_positions, dtype=np.int64))
            extra = sorted(zip(vectors @ query_vector[0], definition_positions), reverse=True)[:40]
            candidates.extend((float(score), pos, store.passages[pos]) for score, pos in extra)
    sentence_groups = []
    all_sentences = []
    for _, _, passage in candidates:
        sentences = evidence_sentences(passage.text)
        if not sentences:
            sentences = [passage.text]
        if patterns:
            # Inspect across PDF line breaks so expansions remain findable in narrow columns.
            flattened = re.sub(r"\s+", " ", passage.text)
            for sentence in re.split(r"(?<=[.!?])\s+", flattened):
                if 0 < len(sentence) <= 330 and any(pattern.search(sentence) for pattern in patterns):
                    if sentence not in sentences:
                        sentences.append(sentence)
        sentence_groups.append(sentences)
        all_sentences.extend(sentences)

    sentence_vectors = store.model.encode_document(
        all_sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=64,
    )
    sentence_scores = sentence_vectors @ query_vector[0]

    ranked = []
    offset = 0
    for (chunk_score, position, passage), sentences in zip(candidates, sentence_groups):
        end = offset + len(sentences)
        local_scores = sentence_scores[offset:end].copy()
        if patterns:
            local_scores += [0.42 if any(pattern.search(sentence) for pattern in patterns) else
                             (0.08 if target and target.search(sentence) else -0.10)
                             for sentence in sentences]
        best_index = int(local_scores.argmax())
        best_sentence_score = float(local_scores[best_index])
        excerpt = sentences[best_index]
        # A strong sentence match helps questions find the answer inside a broader chunk.
        lexical_score = float(lexical_scores[position]) if lexical_index is not None else 0.0
        combined_score = 0.25 * chunk_score + 0.65 * best_sentence_score + 0.10 * lexical_score
        ranked.append((combined_score, passage, excerpt))
        offset = end

    ranked.sort(key=lambda item: item[0], reverse=True)
    distinct = []
    seen_excerpts = set()
    for score, passage, excerpt in ranked:
        signature = (passage.file_name, passage.page_number, re.sub(r"\W+", " ", excerpt.casefold()).strip())
        if signature in seen_excerpts:
            continue
        seen_excerpts.add(signature)
        distinct.append(SearchResult(passage, score, len(distinct) + 1, "semantic", excerpt))
        if len(distinct) == k:
            break
    return distinct


def build_lexical_index(passages: list[Passage]):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=50_000)
    try:
        return vectorizer, vectorizer.fit_transform([passage.text for passage in passages])
    except ValueError:
        return None


def tfidf_search(passages: list[Passage], query: str, k: int = 5, *, index=None) -> list[SearchResult]:
    query = query.strip()
    if not passages or not query:
        return []
    index = index if index is not None else build_lexical_index(passages)
    if index is None:
        return []
    vectorizer, matrix = index
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, matrix)[0]
    positions = np.argsort(scores)[::-1][: min(k, len(passages))]
    return [
        SearchResult(passages[int(position)], float(scores[position]), rank, "tfidf")
        for rank, position in enumerate(positions, start=1)
        if scores[position] > 0
    ]


def build_bm25_index(passages: list[Passage], *, k1: float = 1.5, b: float = 0.75) -> BM25Index | None:
    if k1 <= 0:
        raise ValueError("BM25 k1 must be positive")
    if not 0.0 <= b <= 1.0:
        raise ValueError("BM25 b must be between 0 and 1")
    if not passages:
        return None
    tokenized = [tokenize_bm25(passage.text) for passage in passages]
    if not any(tokenized):
        return None
    bm25 = BM25Okapi(tokenized, k1=k1, b=b)
    # BM25Okapi produces non-positive IDFs on 1-2 passage corpora when terms appear in >= half the docs.
    if bm25.average_idf <= 0 or any(val <= 0 for val in bm25.idf.values()):
        bm25.idf = {word: (val if val > 0 else 0.01) for word, val in bm25.idf.items()}
    return BM25Index(bm25=bm25, passages=passages, k1=k1, b=b)


def bm25_search(
    passages: list[Passage],
    query: str,
    k: int = 5,
    *,
    index: BM25Index | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SearchResult]:
    query = query.strip()
    if k < 1 or not passages or not query:
        return []
    index = index if index is not None else build_bm25_index(passages, k1=k1, b=b)
    if index is None or not index.passages:
        return []
    query_tokens = tokenize_bm25(query)
    if not query_tokens:
        return []
    scores = np.asarray(index.bm25.get_scores(query_tokens), dtype=np.float64)
    positions = np.argsort(-scores, kind="stable")[: min(k, len(index.passages))]
    results: list[SearchResult] = []
    for position in positions:
        score = float(scores[int(position)])
        if score <= 0:
            break
        results.append(SearchResult(index.passages[int(position)], score, len(results) + 1, "bm25"))
    return results


def _has_definition_match(passage: Passage, excerpt: str | None, patterns: list[re.Pattern]) -> bool:
    if not patterns:
        return False
    if excerpt and any(pattern.search(excerpt) for pattern in patterns):
        return True
    for sentence in evidence_sentences(passage.text):
        if any(pattern.search(sentence) for pattern in patterns):
            return True
    return any(pattern.search(passage.text) for pattern in patterns)


def hybrid_search(
    store: SemanticIndex,
    query: str,
    k: int = 5,
    *,
    lexical_index=None,
    bm25_index: BM25Index | None = None,
    rrf_k: int = 60,
    k1: float = 1.5,
    b: float = 0.75,
    definition_aware: bool = True,
) -> list[SearchResult]:
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")
    query = query.strip()
    if k < 1 or not store.passages or not query:
        return []

    candidate_k = min(max(k * 4, 20), len(store.passages))
    semantic_hits = semantic_search(
        store,
        query,
        candidate_k,
        lexical_index=lexical_index,
        definition_aware=definition_aware,
    )
    bm25_hits = bm25_search(store.passages, query, candidate_k, index=bm25_index, k1=k1, b=b)

    patterns = definition_patterns(query) if definition_aware else []
    fused: dict[str, dict] = {}
    seen_order = 0

    for hit in semantic_hits:
        pid = hit.passage.passage_id
        entry = fused.get(pid)
        if entry is None:
            entry = {
                "passage": hit.passage,
                "score": 0.0,
                "best_rank": hit.rank,
                "order": seen_order,
                "excerpt": hit.excerpt,
            }
            fused[pid] = entry
            seen_order += 1
        entry["score"] += 1.0 / (rrf_k + hit.rank)
        entry["best_rank"] = min(entry["best_rank"], hit.rank)
        if entry["excerpt"] is None and hit.excerpt is not None:
            entry["excerpt"] = hit.excerpt

    for hit in bm25_hits:
        pid = hit.passage.passage_id
        entry = fused.get(pid)
        if entry is None:
            entry = {
                "passage": hit.passage,
                "score": 0.0,
                "best_rank": hit.rank,
                "order": seen_order,
                "excerpt": None,
            }
            fused[pid] = entry
            seen_order += 1
        entry["score"] += 1.0 / (rrf_k + hit.rank)
        entry["best_rank"] = min(entry["best_rank"], hit.rank)

    # Preserve definition-aware ranking on study queries so high-TF mention passages
    # from BM25 cannot outrank an explicit definition match in RRF fusion.
    if patterns:
        definition_bonus = 1.0 / (rrf_k + 1)
        for entry in fused.values():
            if _has_definition_match(entry["passage"], entry["excerpt"], patterns):
                entry["score"] += definition_bonus

    ordered = sorted(
        fused.values(),
        key=lambda item: (-item["score"], item["best_rank"], item["order"], item["passage"].passage_id),
    )
    return [
        SearchResult(item["passage"], float(item["score"]), rank, "hybrid", item["excerpt"])
        for rank, item in enumerate(ordered[:k], start=1)
    ]
