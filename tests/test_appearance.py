"""Tests for separating Streamlit appearance logic from core/."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from frontend import appearance


ROOT = Path(__file__).resolve().parents[1]


class AppearanceSeparationTests(unittest.TestCase):
    def test_core_has_no_streamlit_imports_or_appearance_module(self):
        self.assertFalse((ROOT / "core" / "appearance.py").exists())
        for path in (ROOT / "core").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "streamlit" or alias.name.startswith("streamlit."),
                            f"Unexpected streamlit import in {path}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module == "streamlit" or node.module.startswith("streamlit."),
                        f"Unexpected streamlit import in {path}",
                    )

    def test_palettes_loaded_and_theme_behavior_preserved(self):
        self.assertIn("paper", appearance.PALETTES)
        self.assertIn("midnight", appearance.PALETTES)
        self.assertEqual(appearance.PALETTES["paper"]["mode"], "light")
        self.assertEqual(appearance.PALETTES["midnight"]["mode"], "dark")

    def test_choose_appearance_and_apply_palette(self):
        fake_session: dict = {}
        fake_params: dict = {"mode": "dark", "theme": "mocha", "light_theme": "paper"}
        html_calls: list[str] = []

        def fake_selectbox(label, options, index=0, format_func=None, key=None):
            if key and key in fake_session and fake_session[key] in options:
                return fake_session[key]
            choice = options[index] if 0 <= index < len(options) else options[0]
            if key:
                fake_session[key] = choice
            return choice

        fake_st = SimpleNamespace(
            session_state=fake_session,
            query_params=fake_params,
            selectbox=fake_selectbox,
            caption=lambda _text: None,
            html=lambda markup: html_calls.append(markup),
        )

        with patch.object(appearance, "st", fake_st), patch.object(
            appearance, "system_scheme", return_value=SimpleNamespace(dark=False)
        ):
            palette, dark = appearance.choose_appearance()
            appearance.apply_palette(palette, dark)

        self.assertTrue(dark)
        self.assertEqual(palette, appearance.PALETTES["mocha"])
        self.assertEqual(fake_params["mode"], "dark")
        self.assertEqual(fake_params["theme"], "mocha")
        self.assertNotIn("light_theme", fake_params)
        self.assertEqual(len(html_calls), 1)
        self.assertIn("color-scheme: dark", html_calls[0])
        self.assertIn("#7a5ad8", html_calls[0])

    def test_root_app_imports_and_starts_without_errors(self):
        import httpx
        from streamlit.testing.v1 import AppTest
        from frontend.api_client import DocuMindApiClient

        def offline(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline")

        mock_client = DocuMindApiClient(
            "http://testserver",
            client=httpx.Client(transport=httpx.MockTransport(offline)),
        )
        with patch("frontend.app.build_api_client", return_value=mock_client):
            app_test = AppTest.from_file(str(ROOT / "app.py")).run(timeout=15)
        self.assertFalse(app_test.exception, f"AppTest raised: {app_test.exception}")
        self.assertTrue(any(title.value == "DocuMind" for title in app_test.title))


if __name__ == "__main__":
    unittest.main()
