"""Tests verifying Streamlit frontend decoupling and end-to-end API client usage."""
import ast
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pymupdf
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from frontend.api_client import DocuMindApiClient


ROOT = Path(__file__).resolve().parents[1]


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
        ("dmb", ("dmb", "dehazing mamba block", "haze")),
    )

    def _encode(self, texts: list[str]) -> np.ndarray:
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


class FrontendMigrationTests(unittest.TestCase):
    def test_frontend_and_root_app_do_not_import_backend_services_or_ml_libs(self):
        forbidden_prefixes = (
            "backend.store",
            "backend.services",
            "backend.main",
            "core.ingest",
            "core.retrieval",
            "core.evaluation",
            "sentence_transformers",
            "faiss",
            "pymupdf",
            "sklearn",
        )
        targets = [ROOT / "app.py", *(ROOT / "frontend").glob("*.py")]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules: list[str] = []
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                for mod in modules:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(
                            mod == prefix or mod.startswith(prefix + "."),
                            f"Forbidden direct import '{mod}' found in {path}",
                        )

    def test_streamlit_app_uses_api_client_for_search_and_evaluation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            fastapi_app = create_app(
                settings=Settings(_env_file=None, DOCUMIND_DATA_DIR=Path(tmpdir) / "data"),
                model=_FakeEmbedder(),
            )
            try:
                pdf_bytes = _make_pdf(["The Dehazing Mamba Block (DMB) removes haze efficiently."])

                with TestClient(fastapi_app) as test_http:
                    api_client = DocuMindApiClient("http://testserver", api_prefix="/api/v1", client=test_http)
                    with patch("frontend.app.build_api_client", return_value=api_client):
                        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=15)
                        self.assertFalse(at.exception, f"Initial render raised: {at.exception}")

                        # Simulate indexed collection in backend & session state (since AppTest has no upload helper).
                        creds = api_client.create_collection()
                        ingest = api_client.upload_documents(creds.collection_id, creds.collection_token, [("paper.pdf", pdf_bytes)])
                        at.session_state["collection_id"] = creds.collection_id
                        at.session_state["collection_token"] = creds.collection_token
                        at.session_state["documents"] = ingest.added_documents
                        at.session_state["passage_count"] = ingest.total_passages
                        at.run(timeout=15)

                        self.assertFalse(at.exception, f"Rerun with indexed docs raised: {at.exception}")
                        self.assertIsNone(at.session_state["search_results"])

                        # Submit search through the Streamlit form.
                        at.text_input[0].set_value("What is DMB?")
                        at.button(key="FormSubmitter:search-Search").click().run(timeout=15)
                        self.assertFalse(at.exception, f"Search raised: {at.exception}")
                        search_state = at.session_state["search_results"]
                        self.assertIsNotNone(search_state)
                        _query, results_by_method = search_state
                        self.assertEqual(set(results_by_method.keys()), {"hybrid", "semantic", "bm25", "tfidf"})
                        self.assertEqual(results_by_method["hybrid"][0].file_name, "paper.pdf")
                        self.assertEqual(results_by_method["semantic"][0].fields[0].label, "DMB")
                        self.assertEqual(results_by_method["bm25"][0].file_name, "paper.pdf")

                        # Verify collection token is never exposed in rendered markdown/text/captions.
                        rendered_texts = [el.value for el in (*at.markdown, *at.text, *at.caption)]
                        for rendered in rendered_texts:
                            self.assertNotIn(creds.collection_token, rendered)

                        # Submit evaluation through the Streamlit UI.
                        at.text_area[0].set_value(
                            '[{"query": "What is DMB?", "relevant": [{"file": "paper.pdf", "page": 1}]}]'
                        )
                        eval_button = next(btn for btn in at.button if btn.label == "Evaluate retrieval")
                        eval_button.click().run(timeout=15)
                        self.assertFalse(at.exception, f"Evaluate raised: {at.exception}")
                        self.assertTrue(any(m.label == "MRR" and m.value == "1.000" for m in at.metric))
                        self.assertTrue(any(m.label == "nDCG@k" and m.value == "1.000" for m in at.metric))
            finally:
                fastapi_app.state.store.close()


if __name__ == "__main__":
    unittest.main()
