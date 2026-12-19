"""Run from documind: python -m unittest discover -s tests -v.

Set DOCUMIND_TEST_MODEL to the cached model name to include actual embedding checks.
"""
import os
import unittest

from core.definitions import definition_patterns, evidence_sentences, study_term


class StudyQuestions(unittest.TestCase):
    def test_term_extraction(self):
        for query, term in [("what is heuristic?", "heuristic"), ("Define an admissible heuristic", "admissible heuristic"),
                            ("meaning of entropy", "entropy"), ("what does dmb stand for", "dmb"),
                            ("heuristic", "heuristic"), ("what is a heuristic in artificial intelligence?", "heuristic")]:
            self.assertEqual(study_term(query), term)
        self.assertIsNone(study_term("How does the algorithm choose the next node?"))

    def test_definition_not_merely_a_mention(self):
        patterns = definition_patterns("what is heuristic")
        for text in ["A heuristic is a rule of thumb for solving a problem.",
                     "Heuristics are practical strategies.", "This rule of thumb is called a heuristic."]:
            self.assertTrue(any(pattern.search(text) for pattern in patterns), text)
        for text in ["Heuristic results appear in table 4.", "The heuristic is discussed in chapter 6.",
                     "The heuristic is not defined in this appendix."]:
            self.assertFalse(any(pattern.search(text) for pattern in patterns), text)

    def test_pdf_lines_and_acronyms(self):
        text = "A heuristic is a rule of thumb\nthat guides a search. It does not guarantee optimality."
        self.assertIn("thumb that guides", evidence_sentences(text)[0])
        patterns = definition_patterns("what is dmb")
        self.assertTrue(any(pattern.search("Dehazing Mamba Block (DMB) combines global and local features.") for pattern in patterns))


@unittest.skipUnless(os.getenv("DOCUMIND_TEST_MODEL"), "Set DOCUMIND_TEST_MODEL for real model checks")
class EmbeddingRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sentence_transformers import SentenceTransformer
        from core.retrieval import build_semantic_index, build_lexical_index
        from core.types import Passage
        cls.model = SentenceTransformer(os.environ["DOCUMIND_TEST_MODEL"])
        cls.passages = [
            Passage("mention", "notes.pdf", 1, "Heuristic search is discussed in the results. A heuristic was tested on graphs. Table 4 compares heuristic runtime."),
            Passage("definition", "notes.pdf", 2, "Search strategies guide exploration. A heuristic is a rule of thumb that\nhelps find a useful solution quickly without guaranteeing an optimal answer. It reduces the work required."),
            Passage("entropy", "notes.pdf", 3, "Entropy is a measure of uncertainty in a probability distribution. It is high when outcomes are equally likely."),
            Passage("acronym", "notes.pdf", 4, "The Dehazing Mamba Block (DMB) combines global context with local features to remove haze."),
            Passage("admissible", "notes.pdf", 5, "An admissible heuristic never overestimates the true cost to reach the goal. A search can use it to find an optimal path."),
        ]
        cls.index = build_semantic_index(cls.passages, cls.model)
        cls.lexical = build_lexical_index(cls.passages)

    def test_learning_queries(self):
        from core.retrieval import semantic_search
        for query, expected in [("what is heuristic", "definition"), ("heuristic", "definition"),
                                ("define heuristics", "definition"), ("meaning of entropy", "entropy"),
                                ("what does DMB stand for", "acronym"),
                                ("Which heuristic never overestimates the remaining cost?", "admissible")]:
            with self.subTest(query=query):
                results = semantic_search(self.index, query, 3, lexical_index=self.lexical)
                self.assertEqual(results[0].passage.passage_id, expected, [(r.passage.passage_id, r.score) for r in results])
                self.assertTrue(results[0].excerpt)


class FakeEmbedder:
    """Deterministic offline embedder implementing the SentenceTransformer methods used by core."""

    _CONCEPTS = (
        ("heuristic", ("heuristic", "heuristics", "rule of thumb")),
        ("entropy", ("entropy", "uncertainty", "probability")),
        ("dmb", ("dmb", "dehazing mamba block", "haze")),
        ("admissible", ("admissible", "overestimates", "optimal")),
        ("filler", ("benchmark", "appendix", "table")),
    )

    def _encode(self, texts: list[str]) -> "np.ndarray":
        import numpy as np

        rows = []
        for text in texts:
            lowered = text.casefold()
            vec = np.zeros(len(self._CONCEPTS) + 1, dtype=np.float32)
            for idx, (_name, keywords) in enumerate(self._CONCEPTS):
                vec[idx] = float(sum(lowered.count(keyword) for keyword in keywords))
            if float(np.linalg.norm(vec)) == 0.0:
                vec[-1] = 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm)
        return np.vstack(rows)

    def encode_document(self, texts: list[str], **_kwargs):
        return self._encode(texts)

    def encode_query(self, texts: list[str], **_kwargs):
        return self._encode(texts)


class DeterministicRetrieval(unittest.TestCase):
    def test_build_semantic_index_empty_raises(self):
        from core.retrieval import build_semantic_index

        with self.assertRaisesRegex(ValueError, "Index at least one passage"):
            build_semantic_index([], FakeEmbedder())

    def test_semantic_search_empty_query_returns_empty(self):
        from core.retrieval import build_semantic_index, semantic_search
        from core.types import Passage

        index = build_semantic_index([Passage("p1", "notes.pdf", 1, "A heuristic guides search.")], FakeEmbedder())
        self.assertEqual(semantic_search(index, "   ", 5), [])

    def test_semantic_search_prefers_definitions_and_acronyms(self):
        from core.retrieval import build_lexical_index, build_semantic_index, semantic_search
        from core.types import Passage

        passages = [
            Passage("mention", "notes.pdf", 1, "Heuristic runtime appears in table 4. A heuristic was tested on graphs."),
            Passage("definition", "notes.pdf", 2, "Search strategies vary. A heuristic is a rule of thumb that\nguides exploration quickly."),
            Passage("entropy", "notes.pdf", 3, "Entropy is a measure of uncertainty in a probability distribution."),
            Passage("acronym", "notes.pdf", 4, "The Dehazing Mamba Block (DMB) removes haze efficiently."),
        ]
        embedder = FakeEmbedder()
        index = build_semantic_index(passages, embedder)
        lexical = build_lexical_index(passages)

        for query, expected_id in [
            ("what is heuristic", "definition"),
            ("meaning of entropy", "entropy"),
            ("what does DMB stand for", "acronym"),
        ]:
            with self.subTest(query=query):
                results = semantic_search(index, query, 3, lexical_index=lexical)
                self.assertEqual(results[0].passage.passage_id, expected_id)
                self.assertEqual(results[0].rank, 1)
                self.assertEqual(results[0].method, "semantic")
                self.assertTrue(results[0].excerpt)

    def test_semantic_search_recalls_buried_definition_outside_faiss_topk(self):
        from core.retrieval import build_semantic_index, semantic_search
        from core.types import Passage

        passages = [
            Passage(
                f"filler-{i}",
                "notes.pdf",
                i + 1,
                "Heuristic benchmark table entry. Heuristic heuristic appendix runtime comparison.",
            )
            for i in range(45)
        ]
        # Many unrelated concept words dilute chunk cosine so it sits outside FAISS top-40,
        # while the definition pattern rescues it at the collection scan stage.
        passages.append(
            Passage(
                "buried-def",
                "notes.pdf",
                46,
                "Entropy probability uncertainty appendix table benchmark. "
                "A heuristic is a practical rule of thumb for fast problem solving.",
            )
        )
        index = build_semantic_index(passages, FakeEmbedder())
        results = semantic_search(index, "what is heuristic", k=3)
        self.assertEqual(results[0].passage.passage_id, "buried-def")

    def test_semantic_search_deduplicates_identical_page_excerpts(self):
        from core.retrieval import build_semantic_index, semantic_search
        from core.types import Passage

        passages = [
            Passage("p1", "notes.pdf", 2, "A heuristic is a rule of thumb for search."),
            Passage("p2", "notes.pdf", 2, "A heuristic is a rule of thumb for search!"),
            Passage("p3", "notes.pdf", 5, "A heuristic is a rule of thumb for search."),
        ]
        index = build_semantic_index(passages, FakeEmbedder())
        results = semantic_search(index, "what is heuristic", k=5)
        self.assertEqual(len(results), 2)
        self.assertEqual({r.passage.page_number for r in results}, {2, 5})

    def test_tfidf_search_and_empty_vocabulary(self):
        from core.retrieval import build_lexical_index, tfidf_search
        from core.types import Passage

        stopword_only = [Passage("s1", "empty.pdf", 1, "the and is of to")]
        self.assertIsNone(build_lexical_index(stopword_only))
        self.assertEqual(tfidf_search(stopword_only, "heuristic", k=3), [])
        self.assertEqual(tfidf_search([], "heuristic", k=3), [])

        passages = [
            Passage("p1", "doc.pdf", 1, "Binary search trees maintain sorted keys."),
            Passage("p2", "doc.pdf", 2, "Admissible heuristic functions guide A* search."),
            Passage("p3", "doc.pdf", 3, "Completely unrelated cooking recipe notes."),
        ]
        self.assertEqual(tfidf_search(passages, "   ", k=3), [])
        results = tfidf_search(passages, "admissible heuristic", k=3)
        self.assertEqual([r.passage.passage_id for r in results], ["p2"])
        self.assertEqual(results[0].method, "tfidf")
        self.assertIsNone(results[0].excerpt)
        self.assertEqual(results[0].rank, 1)


class BM25AndHybridRetrievalTests(unittest.TestCase):
    def test_bm25_tokenization_handles_punctuation_case_and_empty_text(self):
        from core.retrieval import tokenize_bm25

        self.assertEqual(
            tokenize_bm25("The Dehazing Mamba Block (DMB), COVID-19 & Precision@K!"),
            ["the", "dehazing", "mamba", "block", "dmb", "covid", "19", "precision", "k"],
        )
        self.assertEqual(tokenize_bm25(""), [])
        self.assertEqual(tokenize_bm25("... --- !!!"), [])

    def test_bm25_small_corpus_empty_and_stable_ties(self):
        from core.retrieval import bm25_search, build_bm25_index
        from core.types import Passage

        self.assertIsNone(build_bm25_index([]))
        self.assertIsNone(build_bm25_index([Passage("p0", "a.pdf", 1, "--- !!!")]))
        self.assertEqual(bm25_search([], "heuristic", k=3), [])

        with self.assertRaises(ValueError):
            build_bm25_index([Passage("p1", "a.pdf", 1, "hello")], k1=0.0)
        with self.assertRaises(ValueError):
            build_bm25_index([Passage("p1", "a.pdf", 1, "hello")], b=1.5)

        # Single-passage and two-passage collections must still return positive BM25 scores.
        single = [Passage("s1", "one.pdf", 1, "Heuristic search works well.")]
        single_idx = build_bm25_index(single)
        single_hits = bm25_search(single, "heuristic", k=3, index=single_idx)
        self.assertEqual([h.passage.passage_id for h in single_hits], ["s1"])
        self.assertGreater(single_hits[0].score, 0.0)

        tied = [
            Passage("t1", "a.pdf", 1, "alpha beta gamma"),
            Passage("t2", "b.pdf", 1, "alpha beta gamma"),
            Passage("t3", "c.pdf", 1, "unrelated words only"),
        ]
        tied_idx = build_bm25_index(tied)
        tied_hits = bm25_search(tied, "alpha", k=3, index=tied_idx)
        self.assertEqual([h.passage.passage_id for h in tied_hits], ["t1", "t2"])
        self.assertEqual([h.rank for h in tied_hits], [1, 2])
        self.assertEqual(tied_hits[0].method, "bm25")

    def test_hybrid_rrf_fusion_single_list_items_and_definition_preservation(self):
        from core.retrieval import build_bm25_index, build_lexical_index, build_semantic_index, hybrid_search
        from core.types import Passage

        passages = [
            Passage(
                "mention-heavy",
                "notes.pdf",
                1,
                "Heuristic benchmark heuristic table heuristic comparison heuristic runtime heuristic.",
            ),
            Passage(
                "true-def",
                "notes.pdf",
                2,
                "Search strategies guide exploration. A heuristic is a rule of thumb for finding solutions quickly.",
            ),
            Passage(
                "bm25-only-keyword",
                "notes.pdf",
                3,
                "Error code ERR_429 occurs when rate limit is exceeded.",
            ),
            Passage(
                "semantic-only-concept",
                "notes.pdf",
                4,
                "Dehazing Mamba Block removes atmospheric haze efficiently.",
            ),
        ]
        embedder = FakeEmbedder()
        sem_idx = build_semantic_index(passages, embedder)
        lex_idx = build_lexical_index(passages)
        bm25_idx = build_bm25_index(passages)

        # Study/definition query: definition passage must outrank keyword-stuffed mention passage.
        def_hits = hybrid_search(
            sem_idx,
            "what is heuristic",
            k=3,
            lexical_index=lex_idx,
            bm25_index=bm25_idx,
            rrf_k=60,
        )
        self.assertEqual(def_hits[0].passage.passage_id, "true-def")
        self.assertEqual(def_hits[0].method, "hybrid")
        self.assertTrue(def_hits[0].excerpt)
        self.assertEqual(len({h.passage.passage_id for h in def_hits}), len(def_hits))

        # Exact error code query (only BM25 matches ERR_429 meaningfully; semantic still returns candidates).
        kw_hits = hybrid_search(
            sem_idx,
            "ERR_429",
            k=4,
            lexical_index=lex_idx,
            bm25_index=bm25_idx,
            rrf_k=60,
        )
        self.assertIn("bm25-only-keyword", [h.passage.passage_id for h in kw_hits])

    def test_hybrid_rrf_score_formula_exact_calculation(self):
        from unittest.mock import patch
        from core.retrieval import SemanticIndex, hybrid_search
        from core.types import Passage, SearchResult

        p1 = Passage("p1", "doc.pdf", 1, "first passage")
        p2 = Passage("p2", "doc.pdf", 2, "second passage")
        p3 = Passage("p3", "doc.pdf", 3, "third passage")
        store = SemanticIndex(index=None, passages=[p1, p2, p3], model=None)

        sem_mock = [
            SearchResult(p1, 0.9, 1, "semantic", "first excerpt"),
            SearchResult(p2, 0.8, 2, "semantic", "second excerpt"),
        ]
        bm25_mock = [
            SearchResult(p2, 5.0, 1, "bm25"),
            SearchResult(p3, 4.0, 2, "bm25"),
        ]
        with patch("core.retrieval.semantic_search", return_value=sem_mock), patch(
            "core.retrieval.bm25_search", return_value=bm25_mock
        ):
            # Use general how-question so definition_patterns is empty and pure RRF scores are tested.
            hits = hybrid_search(store, "how does caching work", k=3, rrf_k=60)

        self.assertEqual([h.passage.passage_id for h in hits], ["p2", "p1", "p3"])
        self.assertAlmostEqual(hits[0].score, 1 / 62 + 1 / 61)  # in both lists
        self.assertAlmostEqual(hits[1].score, 1 / 61)           # semantic only
        self.assertAlmostEqual(hits[2].score, 1 / 62)           # bm25 only
        self.assertEqual(hits[0].excerpt, "second excerpt")
        self.assertIsNone(hits[2].excerpt)

    def test_benchmark_comparison_across_all_four_retrieval_methods(self):
        from core.evaluation import average_metrics, score_query
        from core.retrieval import (
            bm25_search,
            build_bm25_index,
            build_lexical_index,
            build_semantic_index,
            hybrid_search,
            semantic_search,
            tfidf_search,
        )
        from core.types import Passage

        passages = [
            Passage("def-heur", "notes.pdf", 1, "A heuristic is a rule of thumb that guides search quickly."),
            Passage("ment-heur", "notes.pdf", 2, "Heuristic table benchmark heuristic heuristic comparison."),
            Passage("def-ent", "notes.pdf", 3, "Entropy is a measure of uncertainty in probability."),
            Passage("def-dmb", "notes.pdf", 4, "The Dehazing Mamba Block (DMB) removes haze cleanly."),
            Passage("err-429", "ops.pdf", 1, "Error code E429 indicates request throttling on the gateway."),
            Passage("adm-heur", "notes.pdf", 5, "An admissible heuristic never overestimates optimal cost."),
        ]
        embedder = FakeEmbedder()
        sem_idx = build_semantic_index(passages, embedder)
        lex_idx = build_lexical_index(passages)
        bm25_idx = build_bm25_index(passages)

        benchmark = [
            {"query": "what is heuristic", "relevant": [{"file": "notes.pdf", "page": 1}]},
            {"query": "what does DMB stand for", "relevant": [{"file": "notes.pdf", "page": 4}]},
            {"query": "E429 throttling", "relevant": [{"file": "ops.pdf", "page": 1}]},
            {"query": "Which heuristic never overestimates optimal cost?", "relevant": [{"file": "notes.pdf", "page": 5}]},
        ]

        summaries = {}
        for method in ("hybrid", "semantic", "bm25", "tfidf"):
            rows = []
            for ex in benchmark:
                if method == "hybrid":
                    res = hybrid_search(sem_idx, ex["query"], k=3, lexical_index=lex_idx, bm25_index=bm25_idx)
                elif method == "semantic":
                    res = semantic_search(sem_idx, ex["query"], k=3, lexical_index=lex_idx)
                elif method == "bm25":
                    res = bm25_search(passages, ex["query"], k=3, index=bm25_idx)
                else:
                    res = tfidf_search(passages, ex["query"], k=3, index=lex_idx)
                rows.append(score_query(res, ex["relevant"], k=3))
            summaries[method] = average_metrics(rows)

        # Hybrid combines semantic definition/concept recall with BM25 exact keyword matching (E429).
        self.assertGreaterEqual(summaries["hybrid"]["mrr"], summaries["bm25"]["mrr"])
        self.assertGreaterEqual(summaries["hybrid"]["recall_at_k"], summaries["semantic"]["recall_at_k"])
        self.assertAlmostEqual(summaries["hybrid"]["recall_at_k"], 1.0)

    def test_definition_aware_toggle_preserves_default_and_isolates_definition_boost(self):
        from core.retrieval import (
            build_bm25_index,
            build_lexical_index,
            build_semantic_index,
            hybrid_search,
            semantic_search,
        )
        from core.types import Passage

        passages = [
            Passage(
                "mention-heavy",
                "notes.pdf",
                1,
                "Heuristic benchmark heuristic table heuristic comparison heuristic runtime heuristic.",
            ),
            Passage(
                "true-def",
                "notes.pdf",
                2,
                "Search strategies guide exploration. A heuristic is a rule of thumb for finding solutions quickly.",
            ),
            Passage(
                "lexical-bridge",
                "notes.pdf",
                3,
                "Quorum validation requires an active term heartbeat.",
            ),
        ]
        embedder = FakeEmbedder()
        sem_idx = build_semantic_index(passages, embedder)
        lex_idx = build_lexical_index(passages)
        bm25_idx = build_bm25_index(passages)

        # Default calls match explicit definition_aware=True identically.
        sem_default = semantic_search(sem_idx, "what is heuristic", k=3, lexical_index=lex_idx)
        sem_true = semantic_search(sem_idx, "what is heuristic", k=3, lexical_index=lex_idx, definition_aware=True)
        self.assertEqual(
            [(h.passage.passage_id, h.score) for h in sem_default],
            [(h.passage.passage_id, h.score) for h in sem_true],
        )

        hyb_default = hybrid_search(sem_idx, "what is heuristic", k=3, lexical_index=lex_idx, bm25_index=bm25_idx)
        hyb_true = hybrid_search(
            sem_idx,
            "what is heuristic",
            k=3,
            lexical_index=lex_idx,
            bm25_index=bm25_idx,
            definition_aware=True,
        )
        self.assertEqual(
            [(h.passage.passage_id, h.score) for h in hyb_default],
            [(h.passage.passage_id, h.score) for h in hyb_true],
        )

        # With definition_aware=False, ordinary lexical expansion still retrieves quorum passage cleanly,
        # while the definition bonus is no longer added on definition queries.
        sem_no_def = semantic_search(
            sem_idx,
            "active term heartbeat",
            k=3,
            lexical_index=lex_idx,
            definition_aware=False,
        )
        self.assertIn("lexical-bridge", [h.passage.passage_id for h in sem_no_def])

        hyb_no_def = hybrid_search(
            sem_idx,
            "what is heuristic",
            k=3,
            lexical_index=lex_idx,
            bm25_index=bm25_idx,
            definition_aware=False,
        )
        # Pure RRF score upper bound for two lists at rrf_k=60 is 2 * (1/61) < 0.033;
        # definition-aware adds bonus 1/61 making top score > 0.045 when definition matches.
        self.assertLess(hyb_no_def[0].score, 2.0 / 61.0 + 1e-9)
        self.assertGreater(hyb_true[0].score, 2.0 / 61.0)


if __name__ == '__main__':
    unittest.main()
