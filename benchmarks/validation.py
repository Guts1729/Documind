"""Benchmark dataset loader and strict schema/integrity validator."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from core.types import Passage


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "dataset"


class DatasetValidationError(ValueError):
    """Raised when a benchmark dataset fails structural or referential validation."""


@dataclass(frozen=True)
class BenchmarkRelevanceJudgment:
    """Single graded relevance judgment mapped deterministically to an indexed passage."""

    document_id: str
    file_name: str
    page_number: int
    passage_id: str
    relevance: int

    def to_label_dict(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "file": self.file_name,
            "page": self.page_number,
            "passage_id": self.passage_id,
            "relevance": self.relevance,
        }


@dataclass(frozen=True)
class BenchmarkQuery:
    """Single labeled query in the benchmark evaluation suite."""

    query_id: str
    category: str
    query: str
    relevant: tuple[BenchmarkRelevanceJudgment, ...]


@dataclass(frozen=True)
class BenchmarkDataset:
    """Validated benchmark corpus, queries, and provenance metadata."""

    dataset_name: str
    dataset_version: str
    seed: int
    provenance: dict[str, object]
    categories: tuple[str, ...]
    documents: tuple[dict[str, object], ...]
    passages: tuple[Passage, ...]
    queries: tuple[BenchmarkQuery, ...]


def load_and_validate_dataset(dataset_dir: Path | None = None) -> BenchmarkDataset:
    """Load and validate manifest.json, documents.json, and queries.json."""
    root = Path(dataset_dir or DEFAULT_DATASET_DIR)
    manifest_path = root / "manifest.json"
    docs_path = root / "documents.json"
    queries_path = root / "queries.json"

    for required in (manifest_path, docs_path, queries_path):
        if not required.is_file():
            raise DatasetValidationError(f"Missing benchmark dataset file: {required.name}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        docs_payload = json.loads(docs_path.read_text(encoding="utf-8"))
        queries_payload = json.loads(queries_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON in benchmark dataset: {exc}") from exc

    for key in ("dataset_name", "dataset_version", "seed", "provenance", "categories"):
        if key not in manifest:
            raise DatasetValidationError(f"manifest.json missing '{key}'")

    categories = tuple(str(cat) for cat in manifest["categories"])
    if not categories or len(set(categories)) != len(categories):
        raise DatasetValidationError("manifest.json categories must be non-empty and unique")
    category_set = set(categories)

    raw_docs = docs_payload.get("documents")
    if not isinstance(raw_docs, list) or not raw_docs:
        raise DatasetValidationError("documents.json must contain a non-empty 'documents' array")

    seen_doc_ids: set[str] = set()
    seen_file_names: set[str] = set()
    passage_lookup: dict[str, tuple[str, str, int]] = {}
    passages: list[Passage] = []

    for doc in raw_docs:
        if not isinstance(doc, dict):
            raise DatasetValidationError("Each document entry must be an object")
        doc_id = str(doc.get("document_id", "")).strip()
        file_name = str(doc.get("file_name", "")).strip()
        if not doc_id or not file_name:
            raise DatasetValidationError("Document requires non-empty document_id and file_name")
        if doc_id in seen_doc_ids:
            raise DatasetValidationError(f"Duplicate document_id: {doc_id}")
        if file_name in seen_file_names:
            raise DatasetValidationError(f"Duplicate file_name: {file_name}")
        seen_doc_ids.add(doc_id)
        seen_file_names.add(file_name)

        raw_passages = doc.get("passages")
        if not isinstance(raw_passages, list) or not raw_passages:
            raise DatasetValidationError(f"Document {doc_id} must contain at least one passage")

        for item in raw_passages:
            if not isinstance(item, dict):
                raise DatasetValidationError(f"Invalid passage in document {doc_id}")
            pid = str(item.get("passage_id", "")).strip()
            page_number = item.get("page_number")
            chunk_index = item.get("chunk_index")
            text = str(item.get("text", "")).strip()
            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
                or not isinstance(chunk_index, int)
                or isinstance(chunk_index, bool)
                or chunk_index < 1
            ):
                raise DatasetValidationError(f"Passage {pid} requires positive integer page_number and chunk_index")
            expected_pid = f"{file_name}:{page_number}:{chunk_index}"
            if pid != expected_pid:
                raise DatasetValidationError(
                    f"Passage ID '{pid}' must match deterministic '{expected_pid}'"
                )
            if pid in passage_lookup:
                raise DatasetValidationError(f"Duplicate passage_id: {pid}")
            if not text:
                raise DatasetValidationError(f"Passage {pid} must have non-empty text")
            passage_lookup[pid] = (doc_id, file_name, page_number)
            passages.append(
                Passage(
                    passage_id=pid,
                    file_name=file_name,
                    page_number=page_number,
                    text=text,
                )
            )

    raw_queries = queries_payload.get("queries")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise DatasetValidationError("queries.json must contain a non-empty 'queries' array")

    seen_query_ids: set[str] = set()
    queries: list[BenchmarkQuery] = []
    for q in raw_queries:
        if not isinstance(q, dict):
            raise DatasetValidationError("Each query entry must be an object")
        qid = str(q.get("query_id", "")).strip()
        cat = str(q.get("category", "")).strip()
        text = str(q.get("query", "")).strip()
        if not qid or not text:
            raise DatasetValidationError("Query requires non-empty query_id and query")
        if qid in seen_query_ids:
            raise DatasetValidationError(f"Duplicate query_id: {qid}")
        if cat not in category_set:
            raise DatasetValidationError(f"Query {qid} has unknown category '{cat}'")
        seen_query_ids.add(qid)

        raw_rel = q.get("relevant")
        if not isinstance(raw_rel, list) or not raw_rel:
            raise DatasetValidationError(f"Query {qid} must provide a non-empty 'relevant' list")

        judgments: list[BenchmarkRelevanceJudgment] = []
        seen_target_pids: set[str] = set()
        positive_count = 0
        for rel in raw_rel:
            if not isinstance(rel, dict):
                raise DatasetValidationError(f"Invalid judgment in query {qid}")
            pid = str(rel.get("passage_id", "")).strip()
            file_name = str(rel.get("file", "")).strip()
            doc_id = str(rel.get("document_id", "")).strip()
            page_number = rel.get("page")
            grade = rel.get("relevance")
            if pid not in passage_lookup:
                raise DatasetValidationError(f"Query {qid} references unknown passage_id '{pid}'")
            if pid in seen_target_pids:
                raise DatasetValidationError(f"Query {qid} has duplicate judgment for '{pid}'")
            seen_target_pids.add(pid)
            actual_doc_id, actual_file, actual_page = passage_lookup[pid]
            if doc_id != actual_doc_id or file_name != actual_file or page_number != actual_page:
                raise DatasetValidationError(
                    f"Query {qid} metadata mismatch for passage_id '{pid}'"
                )
            if not isinstance(grade, int) or isinstance(grade, bool) or not 0 <= grade <= 3:
                raise DatasetValidationError(f"Query {qid} relevance must be an integer in 0..3")
            if grade > 0:
                positive_count += 1
            judgments.append(
                BenchmarkRelevanceJudgment(
                    document_id=doc_id,
                    file_name=file_name,
                    page_number=page_number,
                    passage_id=pid,
                    relevance=grade,
                )
            )
        if positive_count == 0:
            raise DatasetValidationError(f"Query {qid} must include at least one positive relevance judgment (>0)")
        if cat == "multi_passage_synthesis" and positive_count < 2:
            raise DatasetValidationError(
                f"Multi-passage synthesis query {qid} must have at least 2 positive passages"
            )
        queries.append(
            BenchmarkQuery(
                query_id=qid,
                category=cat,
                query=text,
                relevant=tuple(judgments),
            )
        )

    return BenchmarkDataset(
        dataset_name=str(manifest["dataset_name"]),
        dataset_version=str(manifest["dataset_version"]),
        seed=int(manifest["seed"]),
        provenance=dict(manifest["provenance"]),
        categories=categories,
        documents=tuple(raw_docs),
        passages=tuple(passages),
        queries=tuple(queries),
    )
