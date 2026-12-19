"""Tests for Phase 6 benchmark dataset validation, runners, ablations, scalability, and API viewer."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from benchmarks.run_benchmark import DeterministicFakeEmbedder, execute_full_benchmark
from benchmarks.runner import run_ablation_study, run_comparative_benchmark
from benchmarks.scalability import generate_synthetic_passages, run_scalability_benchmark
from benchmarks.validation import DEFAULT_DATASET_DIR, DatasetValidationError, load_and_validate_dataset
from frontend.api_client import DocuMindApiClient
from tests.test_api import _FakeApiEmbedder, _make_pdf


ROOT = Path(__file__).resolve().parents[1]


class Phase6BenchmarkTests(unittest.TestCase):
    def test_benchmark_dataset_validates_and_maps_passages_deterministically(self):
        dataset = load_and_validate_dataset(DEFAULT_DATASET_DIR)
        self.assertGreaterEqual(len(dataset.documents), 15)
        self.assertLessEqual(len(dataset.documents), 25)
        self.assertGreaterEqual(len(dataset.queries), 40)
        self.assertLessEqual(len(dataset.queries), 60)

        passage_ids = {p.passage_id for p in dataset.passages}
        self.assertEqual(len(passage_ids), len(dataset.passages))

        for query in dataset.queries:
            pos = [r for r in query.relevant if r.relevance > 0]
            self.assertGreaterEqual(len(pos), 1)
            if query.category == "multi_passage_synthesis":
                self.assertGreaterEqual(len(pos), 2)
            for rel in query.relevant:
                self.assertIn(rel.passage_id, passage_ids)
                self.assertEqual(rel.passage_id.split(":")[0], rel.file_name)

    def test_dataset_validator_rejects_corrupt_labels_and_mismatched_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_dir = Path(tmpdir) / "dataset"
            shutil.copytree(DEFAULT_DATASET_DIR, copy_dir)

            # Corrupt a query target passage_id
            q_path = copy_dir / "queries.json"
            raw_q = json.loads(q_path.read_text(encoding="utf-8"))
            raw_q["queries"][0]["relevant"][0]["passage_id"] = "nonexistent.pdf:1:1"
            q_path.write_text(json.dumps(raw_q), encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_and_validate_dataset(copy_dir)

            # Reset and test invalid grade (>3)
            shutil.copy2(DEFAULT_DATASET_DIR / "queries.json", q_path)
            raw_q = json.loads(q_path.read_text(encoding="utf-8"))
            raw_q["queries"][0]["relevant"][0]["relevance"] = 5
            q_path.write_text(json.dumps(raw_q), encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_and_validate_dataset(copy_dir)

            # Test document passage_id determinism enforcement
            shutil.copy2(DEFAULT_DATASET_DIR / "queries.json", q_path)
            d_path = copy_dir / "documents.json"
            raw_d = json.loads(d_path.read_text(encoding="utf-8"))
            raw_d["documents"][0]["passages"][0]["passage_id"] = "wrong-format"
            d_path.write_text(json.dumps(raw_d), encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_and_validate_dataset(copy_dir)

    def test_comparative_ablation_and_exports_are_deterministic(self):
        dataset = load_and_validate_dataset(DEFAULT_DATASET_DIR)
        model = DeterministicFakeEmbedder()

        run1 = run_comparative_benchmark(dataset, model, k_values=(3, 5), primary_k=5, iterations=2)
        run2 = run_comparative_benchmark(dataset, model, k_values=(3, 5), primary_k=5, iterations=2)

        for method in ("semantic", "bm25", "tfidf", "hybrid"):
            m1 = run1["results_by_k"]["5"]["methods"][method]
            m2 = run2["results_by_k"]["5"]["methods"][method]
            self.assertEqual(m1["ndcg_at_k"], m2["ndcg_at_k"])
            self.assertEqual(m1["mrr"], m2["mrr"])
            self.assertEqual(m1["map_at_k"], m2["map_at_k"])
            self.assertIsNotNone(m1["p50_latency_ms"])
            self.assertIsNotNone(m1["p95_latency_ms"])

        # Category breakdown includes every manifest category.
        cats_in_output = set(run1["results_by_k"]["5"]["by_category"]["hybrid"].keys())
        self.assertEqual(cats_in_output, set(dataset.categories))

        # Ablation covers all variants cleanly.
        ab = run_ablation_study(dataset, model, k=5, iterations=1)
        self.assertEqual(
            set(ab["variants"].keys()),
            {"semantic_no_def", "semantic", "bm25", "tfidf", "hybrid_no_def", "hybrid"},
        )
        self.assertEqual(set(ab["rrf_k_sweep"].keys()), {"20", "60", "100"})

        # Full workflow execution + JSON/CSV/Markdown exports cleanly mark is_real_model=False.
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "results"
            rep_dir = Path(tmpdir) / "reports"
            payload = execute_full_benchmark(
                output_dir=out_dir,
                report_dir=rep_dir,
                use_fake_embedder=True,
                k_values=(3, 5),
                primary_k=5,
                iterations=2,
                scalability_sizes=(25, 50),
                scalability_iterations=2,
            )
            self.assertFalse(payload["environment"]["is_real_model"])
            json_artifact = json.loads((out_dir / "latest_benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(json_artifact["dataset"]["query_count"], len(dataset.queries))
            self.assertTrue((rep_dir / "latest_benchmark_report.md").is_file())

            with (out_dir / "comparative_metrics.csv").open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 8)  # 2 K values x 4 methods

    def test_scalability_generator_and_runner(self):
        p1 = generate_synthetic_passages(30, seed=42)
        p2 = generate_synthetic_passages(30, seed=42)
        self.assertEqual(p1, p2)

        model = DeterministicFakeEmbedder()
        res = run_scalability_benchmark(model, sizes=(30, 60), k=5, iterations=2, seed=42)
        self.assertEqual(res["sizes"], [30, 60])
        self.assertEqual(len(res["tiers"]), 2)
        for tier in res["tiers"]:
            self.assertGreater(tier["index_build_ms"]["semantic"], 0.0)
            self.assertGreater(tier["memory"]["traced_peak_mb"], 0.0)
            for method in ("semantic", "bm25", "tfidf", "hybrid"):
                self.assertIsNotNone(tier["retrieval_latency_ms"][method]["p50_latency_ms"])

    def test_api_evaluate_extended_fields_and_latest_benchmark_endpoint_and_ui(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_dir = tmp_path / "results"
            rep_dir = tmp_path / "reports"
            execute_full_benchmark(
                output_dir=out_dir,
                report_dir=rep_dir,
                use_fake_embedder=True,
                k_values=(3, 5),
                primary_k=5,
                iterations=1,
                scalability_sizes=(20,),
                scalability_iterations=1,
            )

            # 1. Missing artifact -> 404 from /benchmarks/latest
            missing_settings = Settings(
                _env_file=None,
                DOCUMIND_DATA_DIR=tmp_path / "data_missing",
                BENCHMARK_RESULTS_PATH=tmp_path / "nonexistent.json",
            )
            app_missing = create_app(settings=missing_settings, model=_FakeApiEmbedder())
            self.addCleanup(app_missing.state.store.close)
            with TestClient(app_missing) as client_missing:
                self.assertEqual(client_missing.get("/api/v1/benchmarks/latest").status_code, 404)

            # 2. Existing artifact -> 200, backward-compatible /evaluate + extended metrics, and Streamlit renders UI cleanly.
            settings = Settings(
                _env_file=None,
                DOCUMIND_DATA_DIR=tmp_path / "data",
                BENCHMARK_RESULTS_PATH=out_dir / "latest_benchmark.json",
            )
            app = create_app(settings=settings, model=_FakeApiEmbedder())
            self.addCleanup(app.state.store.close)
            with TestClient(app) as client:
                bm = client.get("/api/v1/benchmarks/latest")
                self.assertEqual(bm.status_code, 200)
                self.assertEqual(bm.json()["dataset"]["query_count"], 52)

                created = client.post("/api/v1/collections").json()
                cid, token = created["collection_id"], created["collection_token"]
                headers = {"X-Collection-Token": token}
                pdf = _make_pdf(["A heuristic is a rule of thumb that accelerates search."])
                client.post(
                    f"/api/v1/collections/{cid}/documents",
                    headers=headers,
                    files=[("files", ("guide.pdf", pdf, "application/pdf"))],
                )
                ev = client.post(
                    f"/api/v1/collections/{cid}/evaluate",
                    headers=headers,
                    json={"k": 3, "examples": [{"query": "what is heuristic", "relevant": [{"file": "guide.pdf", "page": 1}]}]},
                )
                self.assertEqual(ev.status_code, 200)
                hybrid_summary = ev.json()["metrics"]["hybrid"]
                self.assertIn("map_at_k", hybrid_summary)
                self.assertIn("hit_rate_at_k", hybrid_summary)
                self.assertIsNotNone(hybrid_summary["p50_latency_ms"])

                api_client = DocuMindApiClient("http://testserver", api_prefix="/api/v1", client=client)
                with patch("frontend.app.build_api_client", return_value=api_client):
                    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=15)
                    self.assertFalse(at.exception, f"App render with benchmark viewer raised: {at.exception}")
                    self.assertTrue(
                        any("documind-phase6-benchmark" in cap.value for cap in at.caption),
                        "Expected pre-generated benchmark summary caption in Streamlit UI",
                    )


if __name__ == "__main__":
    unittest.main()
