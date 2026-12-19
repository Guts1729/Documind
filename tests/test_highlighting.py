"""Characterization tests for sentence excerpts, field extraction, and HTML highlighting."""
import re
import unittest

import numpy as np

from core.highlighting import (
    highlight_query_terms,
    highlight_relevant_text,
    relevant_excerpt,
    relevant_fields,
    split_sentences,
)


class _FakeScoreModel:
    _VOCAB = ("heuristic", "optimal", "latency", "timeout", "refund", "window", "dmb", "haze", "days")

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.casefold()
            vec = np.array([1.0 if re.search(rf"\b{word}\b", lowered) else 0.0 for word in self._VOCAB], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            vectors.append(vec / norm if norm > 0 else vec)
        return np.vstack(vectors)

    def encode_query(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)

    def encode_document(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)


class _FailingModel:
    def encode_query(self, *_args, **_kwargs):
        raise RuntimeError("model unavailable")

    def encode_document(self, *_args, **_kwargs):
        raise RuntimeError("model unavailable")


class HighlightingTests(unittest.TestCase):
    def test_split_sentences_prefers_substantial_and_falls_back(self):
        text = "Title\nA heuristic never guarantees an optimal path.\nOk\nIt reduces search work in practice."
        sentences = split_sentences(text)
        self.assertEqual(
            sentences,
            [
                "A heuristic never guarantees an optimal path.",
                "It reduces search work in practice.",
            ],
        )
        self.assertEqual(split_sentences("Short note\nAnother bit"), ["Short note", "Another bit"])

    def test_relevant_excerpt_semantic_and_fallback(self):
        text = (
            "The system logs metrics every minute in JSON format. "
            "The refund window is thirty days from purchase. "
            "Support hours run Monday through Friday."
        )
        model = _FakeScoreModel()
        self.assertEqual(
            relevant_excerpt(text, "What is the refund window?", model),
            "The refund window is thirty days from purchase.",
        )
        self.assertEqual(
            relevant_excerpt(text, "   ", model),
            "The system logs metrics every minute in JSON format.",
        )
        self.assertEqual(relevant_excerpt("   ", "refund", model), "")
        self.assertEqual(
            relevant_excerpt(text, "refund window days", _FailingModel()),
            "The refund window is thirty days from purchase.",
        )

    def test_relevant_fields_acronyms_key_value_and_fallback(self):
        text = (
            "The Dehazing Mamba Block (DMB) removes atmospheric haze.\n"
            "Refund Window: 30 days\n"
            "Max Latency = 120 ms\n"
            "Author: Jane Doe"
        )
        fields = relevant_fields(text, "What is DMB and refund window?", _FakeScoreModel(), limit=3)
        self.assertIn(("DMB", "Dehazing Mamba Block"), fields)
        self.assertIn(("Refund Window", "30 days"), fields)
        self.assertNotIn(("Author", "Jane Doe"), fields)

        fallback = relevant_fields(text, "latency timeout", _FailingModel(), limit=2)
        self.assertEqual(fallback, [("Max Latency", "120 ms")])

    def test_highlight_query_terms_escapes_html_and_skips_single_chars(self):
        rendered = highlight_query_terms('A <script>heuristic</script> & a test', "a heuristic")
        self.assertIn("&lt;script&gt;<mark class=\"dm-query-hit\">heuristic</mark>&lt;/script&gt; &amp; a test", rendered)
        self.assertNotIn('<mark class="dm-query-hit">A</mark>', rendered)

    def test_highlight_relevant_text_marks_sentence_and_falls_back(self):
        passage = "Intro text. A heuristic\nguides search quickly. Closing note."
        excerpt = "A heuristic guides search quickly."
        rendered = highlight_relevant_text(passage, excerpt, "heuristic")
        self.assertIn('<mark class="dm-relevant-sentence">', rendered)
        self.assertIn('<mark class="dm-query-hit">heuristic</mark>', rendered)

        fallback = highlight_relevant_text("Plain <tag> text about heuristic.", "non matching excerpt", "heuristic")
        self.assertNotIn('<mark class="dm-relevant-sentence">', fallback)
        self.assertIn("&lt;tag&gt;", fallback)
        self.assertIn('<mark class="dm-query-hit">heuristic</mark>', fallback)


if __name__ == "__main__":
    unittest.main()
