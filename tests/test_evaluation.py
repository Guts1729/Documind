"""Characterization tests for retrieval evaluation metrics."""
import unittest

from core.evaluation import average_metrics, score_query
from core.types import Passage, SearchResult


def _hit(file_name: str, page: int, chunk: int, rank: int) -> SearchResult:
    passage = Passage(
        passage_id=f"{file_name}:{page}:{chunk}",
        file_name=file_name,
        page_number=page,
        text=f"Text on page {page}",
    )
    return SearchResult(passage=passage, score=1.0 / rank, rank=rank, method="semantic")


class EvaluationTests(unittest.TestCase):
    def test_empty_labels_returns_none_metrics(self):
        results = [_hit("a.pdf", 1, 1, 1)]
        self.assertEqual(
            score_query(results, [], k=5),
            {"precision_at_k": None, "recall_at_k": None, "mrr": None, "ndcg_at_k": None},
        )

    def test_page_level_scoring_deduplicates_chunks_from_same_page(self):
        results = [
            _hit("other.pdf", 1, 1, 1),
            _hit("policy.pdf", 4, 1, 2),
            _hit("policy.pdf", 4, 2, 3),
            _hit("policy.pdf", 7, 1, 4),
        ]
        labels = [
            {"file": "policy.pdf", "page": 4},
            {"file": "policy.pdf", "page": 9},
        ]
        metrics = score_query(results, labels, k=3)
        self.assertAlmostEqual(metrics["precision_at_k"], 1 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.5)
        self.assertAlmostEqual(metrics["mrr"], 0.5)

    def test_whole_file_label_supersedes_page_labels_for_same_file(self):
        results = [
            _hit("eng.pdf", 2, 1, 1),
            _hit("eng.pdf", 8, 1, 2),
            _hit("faq.pdf", 3, 1, 3),
        ]
        labels = [
            {"file": "eng.pdf"},
            {"file": "eng.pdf", "page": 99},
            {"file": "faq.pdf", "page": 3},
        ]
        metrics = score_query(results, labels, k=3)
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 1.0)

    def test_no_relevant_hits_gives_zero_scores(self):
        results = [_hit("a.pdf", 1, 1, 1)]
        metrics = score_query(results, [{"file": "b.pdf", "page": 2}], k=5)
        self.assertEqual(metrics, {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0})

    def test_average_metrics_ignores_none_rows(self):
        avg = average_metrics([
            {"precision_at_k": 0.5, "recall_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0},
            {"precision_at_k": None, "recall_at_k": None, "mrr": None, "ndcg_at_k": None},
            {"precision_at_k": 0.0, "recall_at_k": 0.5, "mrr": 0.5, "ndcg_at_k": 0.5},
        ])
        self.assertAlmostEqual(avg["precision_at_k"], 0.25)
        self.assertAlmostEqual(avg["recall_at_k"], 0.75)
        self.assertAlmostEqual(avg["mrr"], 0.75)
        self.assertAlmostEqual(avg["ndcg_at_k"], 0.75)

        all_none = average_metrics([{"precision_at_k": None, "recall_at_k": None, "mrr": None, "ndcg_at_k": None}])
        self.assertEqual(all_none, {"precision_at_k": None, "recall_at_k": None, "mrr": None, "ndcg_at_k": None})

    def test_ndcg_graded_relevance_and_rank_sensitivity(self):
        import math

        labels = [
            {"file": "best.pdf", "page": 1, "relevance": 2.0},
            {"file": "good.pdf", "page": 1, "relevance": 1.0},
            {"file": "irrelevant.pdf", "page": 1, "relevance": 0.0},
        ]
        ideal_order = [_hit("best.pdf", 1, 1, 1), _hit("good.pdf", 1, 1, 2)]
        swapped_order = [_hit("good.pdf", 1, 1, 1), _hit("best.pdf", 1, 1, 2)]

        ideal_metrics = score_query(ideal_order, labels, k=2)
        swapped_metrics = score_query(swapped_order, labels, k=2)

        self.assertAlmostEqual(ideal_metrics["ndcg_at_k"], 1.0)
        expected_swapped_dcg = 1.0 / math.log2(2) + 2.0 / math.log2(3)
        expected_idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
        self.assertAlmostEqual(swapped_metrics["ndcg_at_k"], expected_swapped_dcg / expected_idcg)
        self.assertGreater(ideal_metrics["ndcg_at_k"], swapped_metrics["ndcg_at_k"])

        # Duplicate chunk on the same relevant page must not inflate nDCG above 1.0.
        dup_results = [_hit("best.pdf", 1, 1, 1), _hit("best.pdf", 1, 2, 2)]
        dup_metrics = score_query(dup_results, [{"file": "best.pdf", "page": 1, "relevance": 2.0}], k=2)
        self.assertAlmostEqual(dup_metrics["ndcg_at_k"], 1.0)

    def test_map_at_k_hit_rate_and_passage_level_relevance(self):
        from core.evaluation import latency_summary_ms

        # Two passages on the SAME page: doc.pdf:1:1 (relevance=3) and doc.pdf:1:2 (distractor relevance=0).
        results = [
            _hit("doc.pdf", 1, 2, 1),  # distractor rank 1
            _hit("doc.pdf", 1, 1, 2),  # hit #1 at rank 2 (P@2 = 1/2)
            _hit("other.pdf", 2, 1, 3),  # hit #2 at rank 3 (P@3 = 2/3)
        ]
        labels = [
            {"file": "doc.pdf", "page": 1, "passage_id": "doc.pdf:1:2", "relevance": 0},
            {"file": "doc.pdf", "page": 1, "passage_id": "doc.pdf:1:1", "relevance": 3},
            {"file": "other.pdf", "page": 2, "passage_id": "other.pdf:2:1", "relevance": 2},
            {"file": "third.pdf", "page": 1, "passage_id": "third.pdf:1:1", "relevance": 1},
            {"file": "fourth.pdf", "page": 1, "passage_id": "fourth.pdf:1:1", "relevance": 1},
        ]
        # Positive targets = 4, K = 3 -> truncated AP@3 denominator = min(4, 3) = 3.
        # Hits at ranks 2 and 3 -> (0.5 + 2/3) / 3.
        metrics = score_query(results, labels, k=3, include_extended=True)
        expected_ap = (0.5 + 2.0 / 3.0) / 3.0
        self.assertAlmostEqual(metrics["map_at_k"], expected_ap)
        self.assertEqual(metrics["hit_rate_at_k"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 0.5)
        self.assertAlmostEqual(metrics["precision_at_k"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.5)

        # Duplicate passage_id in top-k must not inflate MAP@K or Hit Rate@K.
        dup_hits = [_hit("doc.pdf", 1, 1, 1), _hit("doc.pdf", 1, 1, 2)]
        dup_ext = score_query(
            dup_hits,
            [{"file": "doc.pdf", "page": 1, "passage_id": "doc.pdf:1:1", "relevance": 3}],
            k=2,
            include_extended=True,
        )
        self.assertAlmostEqual(dup_ext["map_at_k"], 1.0)
        self.assertEqual(dup_ext["hit_rate_at_k"], 1.0)

        # Empty and zero-relevance edge cases match existing conventions cleanly.
        self.assertEqual(
            score_query(results, [], k=3, include_extended=True),
            {
                "precision_at_k": None,
                "recall_at_k": None,
                "mrr": None,
                "ndcg_at_k": None,
                "map_at_k": None,
                "hit_rate_at_k": None,
            },
        )
        self.assertEqual(
            score_query(
                results,
                [{"file": "doc.pdf", "page": 1, "passage_id": "doc.pdf:1:2", "relevance": 0}],
                k=3,
                include_extended=True,
            ),
            {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "mrr": 0.0,
                "ndcg_at_k": 0.0,
                "map_at_k": 0.0,
                "hit_rate_at_k": 0.0,
            },
        )

        # Latency percentile calculations (empty, single, multi-sample linear interpolation).
        self.assertEqual(
            latency_summary_ms([]),
            {"mean_latency_ms": None, "p50_latency_ms": None, "p95_latency_ms": None},
        )
        self.assertEqual(
            latency_summary_ms([12.5]),
            {"mean_latency_ms": 12.5, "p50_latency_ms": 12.5, "p95_latency_ms": 12.5},
        )
        lat = latency_summary_ms([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertAlmostEqual(lat["mean_latency_ms"], 30.0)
        self.assertAlmostEqual(lat["p50_latency_ms"], 30.0)
        self.assertAlmostEqual(lat["p95_latency_ms"], 48.0)


if __name__ == "__main__":
    unittest.main()
