"""Tests for centralized backend configuration."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.config import Settings, get_settings


class SettingsTests(unittest.TestCase):
    def setUp(self):
        get_settings.cache_clear()

    def tearDown(self):
        get_settings.cache_clear()

    def test_defaults_without_env_file(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.MODEL_NAME, "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(settings.MAX_UPLOAD_MB, 20)
        self.assertEqual(settings.MAX_PDF_PAGES, 500)
        self.assertEqual(settings.CHUNK_WORDS, 180)
        self.assertEqual(settings.CHUNK_OVERLAP_WORDS, 40)
        self.assertEqual(settings.COLLECTION_TTL_SECONDS, 3600)
        self.assertEqual(settings.MAX_COLLECTIONS, 100)
        self.assertEqual(settings.MAX_COLLECTION_BYTES, 100 * 1024 * 1024)
        self.assertIsNone(settings.MODEL_CACHE_DIR)
        self.assertEqual(settings.API_PREFIX, "/api/v1")
        self.assertEqual(settings.BM25_K1, 1.5)
        self.assertEqual(settings.BM25_B, 0.75)
        self.assertEqual(settings.RRF_K, 60)
        self.assertEqual(settings.DOCUMIND_DATA_DIR, Path("data"))
        self.assertEqual(settings.DOCUMIND_DATABASE_PATH, Path("data") / "documind.db")
        self.assertEqual(settings.DOCUMIND_DOCUMENTS_DIR, Path("data") / "documents")
        self.assertEqual(settings.TTL_PERSIST_INTERVAL_SECONDS, 30.0)

    def test_environment_variable_overrides(self):
        env = {
            "MODEL_NAME": "BAAI/bge-small-en-v1.5",
            "MAX_UPLOAD_MB": "50",
            "MAX_PDF_PAGES": "250",
            "CHUNK_WORDS": "220",
            "CHUNK_OVERLAP_WORDS": "30",
            "COLLECTION_TTL_SECONDS": "1800",
            "MAX_COLLECTIONS": "25",
            "MAX_COLLECTION_BYTES": "52428800",
            "MODEL_CACHE_DIR": "/tmp/hf-cache",
            "API_PREFIX": "/api/v2/",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = get_settings()
        self.assertEqual(settings.MODEL_NAME, "BAAI/bge-small-en-v1.5")
        self.assertEqual(settings.MAX_UPLOAD_MB, 50)
        self.assertEqual(settings.MAX_PDF_PAGES, 250)
        self.assertEqual(settings.CHUNK_WORDS, 220)
        self.assertEqual(settings.CHUNK_OVERLAP_WORDS, 30)
        self.assertEqual(settings.COLLECTION_TTL_SECONDS, 1800)
        self.assertEqual(settings.MAX_COLLECTIONS, 25)
        self.assertEqual(settings.MAX_COLLECTION_BYTES, 52428800)
        self.assertEqual(settings.MODEL_CACHE_DIR, Path("/tmp/hf-cache"))
        self.assertEqual(settings.API_PREFIX, "/api/v2")

    def test_hf_home_fallback_and_blank_cache_dir(self):
        with patch.dict(os.environ, {"HF_HOME": "/models"}, clear=True):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.MODEL_CACHE_DIR, Path("/models"))

        with patch.dict(os.environ, {"HF_HOME": "/models", "MODEL_CACHE_DIR": "/override"}, clear=True):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.MODEL_CACHE_DIR, Path("/override"))

        with patch.dict(os.environ, {"MODEL_CACHE_DIR": "   "}, clear=True):
            settings = Settings(_env_file=None)
        self.assertIsNone(settings.MODEL_CACHE_DIR)

    def test_dotenv_file_loading(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "MODEL_NAME=custom/model\n"
                "MAX_UPLOAD_MB=12\n"
                "COLLECTION_TTL_SECONDS=900\n"
                "UNKNOWN_KEY=ignored\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings(_env_file=env_path)
        self.assertEqual(settings.MODEL_NAME, "custom/model")
        self.assertEqual(settings.MAX_UPLOAD_MB, 12)
        self.assertEqual(settings.COLLECTION_TTL_SECONDS, 900)

    def test_invalid_configuration_rejected(self):
        invalid_cases = [
            {"MODEL_NAME": "   "},
            {"MAX_UPLOAD_MB": 0},
            {"MAX_PDF_PAGES": -1},
            {"CHUNK_WORDS": 19},
            {"CHUNK_OVERLAP_WORDS": -1},
            {"CHUNK_WORDS": 100, "CHUNK_OVERLAP_WORDS": 100},
            {"CHUNK_WORDS": 100, "CHUNK_OVERLAP_WORDS": 120},
            {"COLLECTION_TTL_SECONDS": 0},
            {"MAX_COLLECTIONS": 0},
            {"MAX_COLLECTION_BYTES": 0},
            {"API_PREFIX": "api/v1"},
            {"API_PREFIX": "   "},
            {"BM25_K1": 0},
            {"BM25_B": -0.1},
            {"BM25_B": 1.1},
            {"RRF_K": 0},
            {"DOCUMIND_DATA_DIR": "   "},
            {"TTL_PERSIST_INTERVAL_SECONDS": -0.1},
            {"DOCUMIND_DATABASE_PATH": "/tmp/same", "DOCUMIND_DOCUMENTS_DIR": "/tmp/same"},
        ]
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValidationError):
                    Settings(_env_file=None, **overrides)

    def test_storage_path_derivation_and_overrides(self):
        with patch.dict(os.environ, {"DOCUMIND_DATA_DIR": "/srv/documind"}, clear=True):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.DOCUMIND_DATA_DIR, Path("/srv/documind"))
        self.assertEqual(settings.DOCUMIND_DATABASE_PATH, Path("/srv/documind/documind.db"))
        self.assertEqual(settings.DOCUMIND_DOCUMENTS_DIR, Path("/srv/documind/documents"))

        with patch.dict(
            os.environ,
            {
                "DOCUMIND_DATA_DIR": "/srv/documind",
                "DOCUMIND_DATABASE_PATH": "/var/lib/documind.sqlite",
                "DOCUMIND_DOCUMENTS_DIR": "/mnt/pdfs",
                "DOCUMIND_TTL": "60",
                "TTL_PERSIST_INTERVAL_SECONDS": "12.5",
            },
            clear=True,
        ):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.DOCUMIND_DATABASE_PATH, Path("/var/lib/documind.sqlite"))
        self.assertEqual(settings.DOCUMIND_DOCUMENTS_DIR, Path("/mnt/pdfs"))
        self.assertEqual(settings.TTL_PERSIST_INTERVAL_SECONDS, 12.5)


if __name__ == "__main__":
    unittest.main()
