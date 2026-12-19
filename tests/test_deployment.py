"""Tests validating Dockerfiles, Compose topology, and .dockerignore invariants."""
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class DeploymentConfigTests(unittest.TestCase):
    def test_compose_services_ports_volume_network_and_healthchecks(self):
        compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
        services = compose["services"]
        self.assertIn("backend", services)
        self.assertIn("frontend", services)

        backend = services["backend"]
        self.assertEqual(backend["build"]["dockerfile"], "Dockerfile.backend")
        self.assertIn("8000:8000", backend["ports"])
        self.assertIn("model-cache:/models", backend["volumes"])
        self.assertEqual(backend["environment"]["HF_HOME"], "/models")
        self.assertEqual(backend["environment"]["MODEL_CACHE_DIR"], "/models")
        self.assertIn("health/live", " ".join(backend["healthcheck"]["test"]))
        self.assertNotIn("health/ready", " ".join(backend["healthcheck"]["test"]))

        frontend = services["frontend"]
        self.assertEqual(frontend["build"]["dockerfile"], "Dockerfile.frontend")
        self.assertIn("8501:8501", frontend["ports"])
        self.assertEqual(frontend["environment"]["BACKEND_URL"], "http://backend:8000")
        self.assertEqual(frontend["depends_on"]["backend"]["condition"], "service_healthy")
        self.assertIn("_stcore/health", " ".join(frontend["healthcheck"]["test"]))

        self.assertIn("model-cache", compose["volumes"])
        self.assertIn("documind", compose["networks"])

    def test_dockerfiles_single_worker_and_dependency_separation(self):
        backend_df = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
        self.assertIn("--workers", backend_df)
        self.assertIn('"1"', backend_df)
        self.assertIn("EXPOSE 8000", backend_df)
        self.assertIn("health/live", backend_df)

        frontend_df = (ROOT / "Dockerfile.frontend").read_text(encoding="utf-8")
        self.assertIn("EXPOSE 8501", frontend_df)
        self.assertIn("http://backend:8000", frontend_df)
        self.assertIn("streamlit run app.py", frontend_df)

        frontend_reqs = (ROOT / "requirements-frontend.txt").read_text(encoding="utf-8")
        for heavy_pkg in ("torch", "sentence-transformers", "faiss", "PyMuPDF", "scikit-learn"):
            self.assertNotIn(heavy_pkg.lower(), frontend_reqs.lower())

    def test_dockerignore_excludes_secrets_caches_and_tests(self):
        ignore_lines = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for required in (".env", ".git/", "**/__pycache__/", ".venv/", "tests/", "models/"):
            self.assertIn(required, ignore_lines)


if __name__ == "__main__":
    unittest.main()
