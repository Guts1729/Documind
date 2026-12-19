"""Deterministic unit tests for IngestionService, RetrievalService, and EvaluationService."""
from concurrent.futures import ThreadPoolExecutor
import re
import unittest
import uuid

import numpy as np
import pymupdf

from backend.config import Settings
from backend.services.evaluation import EvaluationService
from backend.services.ingestion import (
    IndexBuildError,
    IngestionService,
    PageNotFoundError,
    UploadedFileData,
)
from backend.services.retrieval import EmptyCollectionError, RetrievalService
from backend.store.memory import DocumentNotFoundError, InMemoryCollectionStore
from core.evaluation import average_metrics, score_query
from core.retrieval import bm25_search, hybrid_search, semantic_search, tfidf_search


def _make_pdf(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page(width=595, height=842)
            if text:
                page.insert_text((50, 72), text, fontsize=11)
        return pdf.tobytes()
    finally:
        pdf.close()


class _FakeEmbedder:
    _CONCEPTS = (
        ("heuristic", ("heuristic", "heuristics", "rule of thumb")),
        ("entropy", ("entropy", "uncertainty", "probability")),
        ("dmb", ("dmb", "dehazing mamba block", "haze")),
        ("refund", ("refund", "window", "days")),
    )

    def __init__(self) -> None:
        self.fail_on_encode = False

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.fail_on_encode:
            raise RuntimeError("simulated embedder failure")
        rows = []
        for text in texts:
            lowered = text.casefold()
            vec = np.zeros(len(self._CONCEPTS) + 1, dtype=np.float32)
            for idx, (_name, terms) in enumerate(self._CONCEPTS):
                vec[idx] = float(sum(len(re.findall(re.escape(term), lowered)) for term in terms))
            if float(np.linalg.norm(vec)) == 0.0:
                vec[-1] = 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm)
        return np.vstack(rows)

    def encode_document(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)


class ServicesTests(unittest.TestCase):
    def _build_stack(self, **setting_overrides):
        settings = Settings(_env_file=None, **setting_overrides)
        store = InMemoryCollectionStore(settings)
        model = _FakeEmbedder()
        retrieval = RetrievalService(store, model)
        ingestion = IngestionService(settings, store, retrieval)
        evaluation = EvaluationService(store)
        state, token = store.create_collection()
        return settings, store, model, retrieval, ingestion, evaluation, state.collection_id, token

    def test_ingest_dedup_collisions_and_sanitization(self):
        _s, store, _m, _r, ingestion, _e, cid, token = self._build_stack()
        pdf_a = _make_pdf(["A heuristic is a rule of thumb that guides search."])
        pdf_b = _make_pdf(["Entropy is a measure of uncertainty in probability."])

        outcome1 = ingestion.ingest(
            cid,
            token,
            [
                UploadedFileData(r"C:\fakepath\notes.pdf", pdf_a),
                UploadedFileData("../../duplicate/notes.pdf", pdf_a),
                UploadedFileData("notes.pdf", pdf_b),
            ],
        )
        self.assertEqual(len(outcome1.added_documents), 2)
        self.assertEqual(outcome1.skipped_duplicates, ["notes.pdf"])
        self.assertEqual(outcome1.errors, [])
        self.assertEqual([d.file_name for d in outcome1.added_documents], ["notes.pdf", "notes (2).pdf"])
        self.assertEqual([d.original_name for d in outcome1.added_documents], ["notes.pdf", "notes.pdf"])
        for doc in outcome1.added_documents:
            self.assertEqual(uuid.UUID(doc.document_id).version, 4)
        self.assertEqual(outcome1.total_documents, 2)
        self.assertEqual(outcome1.total_passages, 2)

        outcome2 = ingestion.ingest(cid, token, [UploadedFileData("notes.pdf", pdf_b)])
        self.assertEqual(outcome2.added_documents, [])
        self.assertEqual(outcome2.skipped_duplicates, ["notes.pdf"])
        self.assertEqual(store.get_collection(cid, token).document_count, 2)

    def test_ingest_enforces_upload_size_page_and_collection_memory_limits(self):
        small_pdf = _make_pdf(["Heuristic definition sentence."])
        second_pdf = _make_pdf(["Another document exceeding remaining budget."])
        three_page_pdf = _make_pdf(["Page 1 text.", "Page 2 text.", "Page 3 text."])
        budget = max(len(three_page_pdf), len(small_pdf)) + 100
        # Ensure small_pdf fits in budget, while small_pdf + second_pdf exceeds budget.
        self.assertLess(len(small_pdf), budget)
        self.assertGreater(len(small_pdf) + len(second_pdf), budget)

        _s, _st, _m, _r, ingestion, _e, cid, token = self._build_stack(
            MAX_UPLOAD_MB=1,
            MAX_PDF_PAGES=2,
            MAX_COLLECTION_BYTES=budget,
        )

        oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 50))
        outcome = ingestion.ingest(
            cid,
            token,
            [
                UploadedFileData("huge.pdf", oversized),
                UploadedFileData("long.pdf", three_page_pdf),
                UploadedFileData("good.pdf", small_pdf),
                UploadedFileData("second.pdf", second_pdf),
            ],
        )
        self.assertEqual([d.file_name for d in outcome.added_documents], ["good.pdf"])
        self.assertEqual(len(outcome.errors), 3)
        self.assertIn("1 MB limit", outcome.errors[0].detail)
        self.assertIn("limit is 2", outcome.errors[1].detail)
        self.assertIn("collection memory limit", outcome.errors[2].detail)

    def test_index_rebuild_failure_preserves_existing_documents(self):
        _s, store, model, retrieval, ingestion, _e, cid, token = self._build_stack()
        pdf1 = _make_pdf(["A heuristic is a rule of thumb for search."])
        pdf2 = _make_pdf(["Entropy is a measure of uncertainty."])

        ingestion.ingest(cid, token, [UploadedFileData("first.pdf", pdf1)])
        model.fail_on_encode = True
        with self.assertRaises(IndexBuildError):
            ingestion.ingest(cid, token, [UploadedFileData("second.pdf", pdf2)])

        model.fail_on_encode = False
        state = store.get_collection(cid, token)
        self.assertEqual(state.document_count, 1)
        self.assertEqual(next(iter(state.documents.values())).file_name, "first.pdf")
        hits = retrieval.search(cid, token, "what is heuristic", k=3)
        self.assertEqual(hits["hybrid"][0].file_name, "first.pdf")

    def test_document_deletion_download_and_page_preview(self):
        _s, store, model, retrieval, ingestion, _e, cid, token = self._build_stack()
        pdf1 = _make_pdf(["A heuristic is a rule of thumb for solving a problem."])
        pdf2 = _make_pdf(["Entropy is a measure of uncertainty."])

        outcome = ingestion.ingest(
            cid,
            token,
            [UploadedFileData("first.pdf", pdf1), UploadedFileData("second.pdf", pdf2)],
        )
        doc1, doc2 = outcome.added_documents

        name, raw = ingestion.get_document_file(cid, token, doc1.document_id)
        self.assertEqual(name, "first.pdf")
        self.assertEqual(raw, pdf1)

        png, matched = ingestion.render_page_preview(cid, token, doc1.document_id, 1, excerpt="rule of thumb", dark=True)
        self.assertTrue(matched)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

        with self.assertRaises(PageNotFoundError):
            ingestion.render_page_preview(cid, token, doc1.document_id, 2)

        model.fail_on_encode = True
        with self.assertRaises(IndexBuildError):
            ingestion.delete_document(cid, token, doc1.document_id)
        self.assertEqual(store.get_collection(cid, token).document_count, 2)

        model.fail_on_encode = False
        docs_left, passages_left = ingestion.delete_document(cid, token, doc1.document_id)
        self.assertEqual((docs_left, passages_left), (1, 1))
        self.assertIsNotNone(store.get_collection(cid, token).bm25_index)
        hits = retrieval.search(cid, token, "entropy", k=3)
        self.assertEqual([h.document_id for h in hits["hybrid"]], [doc2.document_id])
        bm25_hits = retrieval.search(cid, token, "entropy", k=3, methods=("bm25",))
        self.assertEqual([h.document_id for h in bm25_hits["bm25"]], [doc2.document_id])

        docs_left, passages_left = ingestion.delete_document(cid, token, doc2.document_id)
        self.assertEqual((docs_left, passages_left), (0, 0))
        self.assertIsNone(store.get_collection(cid, token).bm25_index)
        with self.assertRaises(EmptyCollectionError):
            retrieval.search(cid, token, "entropy")
        with self.assertRaises(DocumentNotFoundError):
            ingestion.delete_document(cid, token, doc2.document_id)

    def test_retrieval_service_returns_enriched_hits_and_validates_inputs(self):
        _s, _st, _m, retrieval, ingestion, _e, cid, token = self._build_stack()
        pdf = _make_pdf([
            "The Dehazing Mamba Block (DMB) removes haze.\nRefund Window: 30 days\nOther: value",
        ])
        doc = ingestion.ingest(cid, token, [UploadedFileData("paper.pdf", pdf)]).added_documents[0]

        results = retrieval.search(cid, token, "What is DMB and refund window?", k=3)
        self.assertEqual(set(results.keys()), {"hybrid"})
        all_results = retrieval.search(
            cid,
            token,
            "What is DMB and refund window?",
            k=3,
            methods=("hybrid", "semantic", "bm25", "tfidf"),
        )
        self.assertEqual(set(all_results.keys()), {"hybrid", "semantic", "bm25", "tfidf"})
        for method in ("hybrid", "semantic", "bm25", "tfidf"):
            hit = all_results[method][0]
            self.assertEqual(hit.document_id, doc.document_id)
            self.assertEqual(hit.file_name, "paper.pdf")
            self.assertEqual(hit.page_number, 1)
            self.assertTrue(hit.excerpt)
            self.assertIn(("DMB", "Dehazing Mamba Block"), hit.fields)

        no_fields = retrieval.search(cid, token, "DMB", k=3, methods=("semantic",), include_fields=False)
        self.assertEqual(no_fields["semantic"][0].fields, [])
        self.assertEqual(
            retrieval.search(cid, token, "   ", k=3, methods=("semantic", "tfidf")),
            {"semantic": [], "tfidf": []},
        )

        with self.assertRaises(ValueError):
            retrieval.search(cid, token, "DMB", k=0)
        with self.assertRaises(ValueError):
            retrieval.search(cid, token, "DMB", methods=("unknown_method",))

    def test_evaluation_service_matches_core_evaluation_parity(self):
        _s, store, _m, _r, ingestion, evaluation, cid, token = self._build_stack()
        ingestion.ingest(
            cid,
            token,
            [
                UploadedFileData(
                    "guide.pdf",
                    _make_pdf([
                        "A heuristic is a rule of thumb for search.",
                        "Entropy is a measure of uncertainty.",
                    ]),
                ),
                UploadedFileData(
                    "policy.pdf",
                    _make_pdf(["The refund window is thirty days from purchase."]),
                ),
            ],
        )

        examples = [
            {"query": "what is heuristic", "relevant": [{"file": "guide.pdf", "page": 1}]},
            {"query": "refund window", "relevant": [{"file": "policy.pdf"}]},
        ]
        service_metrics = evaluation.evaluate(cid, token, examples, k=3)

        state = store.get_collection(cid, token)
        expected_sem = average_metrics(
            score_query(
                semantic_search(state.semantic_index, ex["query"], 3, lexical_index=state.lexical_index),
                ex["relevant"],
                3,
            )
            for ex in examples
        )
        expected_lex = average_metrics(
            score_query(
                tfidf_search(state.passages, ex["query"], 3, index=state.lexical_index),
                ex["relevant"],
                3,
            )
            for ex in examples
        )
        expected_bm25 = average_metrics(
            score_query(
                bm25_search(state.passages, ex["query"], 3, index=state.bm25_index),
                ex["relevant"],
                3,
            )
            for ex in examples
        )
        expected_hybrid = average_metrics(
            score_query(
                hybrid_search(state.semantic_index, ex["query"], 3, lexical_index=state.lexical_index, bm25_index=state.bm25_index),
                ex["relevant"],
                3,
            )
            for ex in examples
        )
        self.assertEqual(service_metrics["semantic"], expected_sem)
        self.assertEqual(service_metrics["tfidf"], expected_lex)
        self.assertEqual(service_metrics["bm25"], expected_bm25)
        self.assertEqual(service_metrics["hybrid"], expected_hybrid)

        with self.assertRaises(ValueError):
            evaluation.evaluate(cid, token, [{"query": "q", "relevant": [{"file": "guide.pdf", "page": 0}]}])
        with self.assertRaises(ValueError):
            evaluation.evaluate(cid, token, [{"query": "q", "relevant": [{"file": "guide.pdf", "page": True}]}])

    def test_concurrent_ingestion_and_search_on_same_collection(self):
        _s, store, _m, retrieval, ingestion, _e, cid, token = self._build_stack()
        ingestion.ingest(cid, token, [UploadedFileData("seed.pdf", _make_pdf(["A heuristic is a rule of thumb."]))])

        def ingest_worker(idx: int):
            pdf = _make_pdf([f"Document {idx} explains entropy and probability {idx}."])
            return ingestion.ingest(cid, token, [UploadedFileData("shared.pdf", pdf)])

        def search_worker(_idx: int):
            return retrieval.search(cid, token, "what is heuristic", k=3)

        with ThreadPoolExecutor(max_workers=6) as pool:
            ingest_futures = [pool.submit(ingest_worker, i) for i in range(6)]
            search_futures = [pool.submit(search_worker, i) for i in range(12)]
            for fut in ingest_futures:
                outcome = fut.result()
                self.assertEqual(len(outcome.added_documents), 1)
            for fut in search_futures:
                res = fut.result()
                self.assertTrue(res["hybrid"])

        state = store.get_collection(cid, token)
        self.assertEqual(state.document_count, 7)
        self.assertEqual(state.passage_count, 7)
        self.assertEqual(len(state.used_names), 7)


if __name__ == "__main__":
    unittest.main()
