"""Characterization tests for PDF ingestion, chunking, and page previews."""
import unittest

import pymupdf

from core.ingest import extract_passages, source_preview


def _build_pdf(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page(width=595, height=842)
            if text:
                page.insert_text((50, 72), text, fontsize=11)
        return pdf.tobytes()
    finally:
        pdf.close()


def _build_two_column_pdf(left_text: str, right_text: str, header: str | None = None) -> bytes:
    pdf = pymupdf.open()
    try:
        page = pdf.new_page(width=595, height=842)
        if header:
            page.insert_textbox(pymupdf.Rect(40, 40, 555, 80), header, fontsize=12)
        page.insert_textbox(pymupdf.Rect(40, 100, 270, 400), left_text, fontsize=10)
        page.insert_textbox(pymupdf.Rect(325, 100, 555, 400), right_text, fontsize=10)
        return pdf.tobytes()
    finally:
        pdf.close()


class IngestionTests(unittest.TestCase):
    def test_extract_passages_metadata_and_pagination(self):
        pdf_bytes = _build_pdf([
            "First page explains heuristic search basics.",
            "Second page discusses entropy and probability.",
        ])
        passages = extract_passages(pdf_bytes, "lecture.pdf")
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0].passage_id, "lecture.pdf:1:1")
        self.assertEqual(passages[0].file_name, "lecture.pdf")
        self.assertEqual(passages[0].page_number, 1)
        self.assertIn("heuristic search basics", passages[0].text)
        self.assertEqual(passages[1].passage_id, "lecture.pdf:2:1")
        self.assertEqual(passages[1].page_number, 2)
        self.assertIn("entropy and probability", passages[1].text)

    def test_extract_passages_word_chunking_overlap_and_line_breaks(self):
        line1 = " ".join(f"alpha{i}" for i in range(15))
        line2 = " ".join(f"beta{i}" for i in range(15))
        pdf_bytes = _build_pdf([f"{line1}\n{line2}"])

        passages = extract_passages(pdf_bytes, "chunks.pdf", chunk_words=20, overlap_words=5)
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0].passage_id, "chunks.pdf:1:1")
        self.assertEqual(passages[1].passage_id, "chunks.pdf:1:2")
        self.assertIn("\n", passages[0].text)

        first_words = passages[0].text.split()
        second_words = passages[1].text.split()
        self.assertEqual(len(first_words), 20)
        self.assertEqual(first_words[-5:], second_words[:5])

    def test_extract_passages_two_column_reading_order(self):
        left = " ".join(f"leftword{i}" for i in range(16))
        right = " ".join(f"rightword{i}" for i in range(16))
        pdf_bytes = _build_two_column_pdf(left, right, header="Section Overview Header")

        passages = extract_passages(pdf_bytes, "columns.pdf")
        self.assertEqual(len(passages), 1)
        text = passages[0].text
        self.assertLess(text.index("Section Overview Header"), text.index("leftword0"))
        self.assertLess(text.index("leftword15"), text.index("rightword0"))

    def test_extract_passages_validation_errors(self):
        valid_pdf = _build_pdf(["Hello DocuMind."])
        with self.assertRaisesRegex(ValueError, "not a PDF"):
            extract_passages(valid_pdf, "notes.txt")
        with self.assertRaisesRegex(ValueError, "not a PDF"):
            extract_passages(b"plain text", "notes.pdf")
        with self.assertRaisesRegex(ValueError, "Chunk size"):
            extract_passages(valid_pdf, "notes.pdf", chunk_words=10, overlap_words=2)
        with self.assertRaisesRegex(ValueError, "Chunk size"):
            extract_passages(valid_pdf, "notes.pdf", chunk_words=20, overlap_words=20)
        with self.assertRaisesRegex(ValueError, "Could not open"):
            extract_passages(b"%PDF-1.4\ncorrupt-payload", "broken.pdf")

        multi_page = _build_pdf(["Page one.", "Page two.", "Page three."])
        with self.assertRaisesRegex(ValueError, "limit is 2"):
            extract_passages(multi_page, "long.pdf", max_pages=2)

        blank_pdf = _build_pdf(["", "   "])
        with self.assertRaisesRegex(ValueError, "No embedded text"):
            extract_passages(blank_pdf, "scanned.pdf")

        pdf = pymupdf.open()
        try:
            page = pdf.new_page()
            page.insert_text((50, 72), "Secret content")
            encrypted = pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw="user",
                owner_pw="owner",
            )
        finally:
            pdf.close()
        with self.assertRaisesRegex(ValueError, "Encrypted PDFs"):
            extract_passages(encrypted, "secret.pdf")

    def test_source_preview_highlights_when_matched_and_renders_png(self):
        pdf_bytes = _build_pdf(["A heuristic is a rule of thumb for solving a problem."])

        png_light, matched_light = source_preview(pdf_bytes, 1, "rule of thumb", dark=False)
        self.assertTrue(matched_light)
        self.assertTrue(png_light.startswith(b"\x89PNG\r\n\x1a\n"))

        png_dark, matched_dark = source_preview(pdf_bytes, 1, "rule of thumb", dark=True)
        self.assertTrue(matched_dark)
        self.assertTrue(png_dark.startswith(b"\x89PNG\r\n\x1a\n"))

        png_unmatched, matched_missing = source_preview(pdf_bytes, 1, "nonexistent phrase", dark=False)
        self.assertFalse(matched_missing)
        self.assertTrue(png_unmatched.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
