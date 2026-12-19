import re
from pathlib import PurePath

import pymupdf

from core.types import Passage


def _reading_order(page) -> str:
    blocks = [block for block in page.get_text("blocks") if block[6] == 0 and block[4].strip()]
    center = (page.rect.x0 + page.rect.x1) / 2
    gutter = page.rect.width * 0.025
    left = [b for b in blocks if b[2] <= center + gutter and len(b[4].split()) >= 12]
    right = [b for b in blocks if b[0] >= center - gutter and len(b[4].split()) >= 12]
    columns_overlap = any(min(l[3], r[3]) - max(l[1], r[1]) > 12 for l in left for r in right)
    if not columns_overlap:
        return page.get_text("text", sort=True)

    ordered = []
    region = []
    for block in sorted(blocks, key=lambda b: (b[1], b[0])):
        if block[0] < center - gutter and block[2] > center + gutter:
            ordered.extend(sorted(region, key=lambda b: (b[0] >= center - gutter, b[1], b[0])))
            region.clear()
            ordered.append(block)
        else:
            region.append(block)
    ordered.extend(sorted(region, key=lambda b: (b[0] >= center - gutter, b[1], b[0])))
    return "\n".join(block[4].strip() for block in ordered)


def source_preview(content: bytes, page_number: int, excerpt: str, dark: bool) -> tuple[bytes, bool]:
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        page = pdf[page_number - 1]
        matches = page.search_for(excerpt, quads=True) if excerpt else []
        if matches:
            annotation = page.add_highlight_annot(matches)
            annotation.set_colors(stroke=(0.48, 0.28, 0.85) if dark else (1, 0.83, 0.17))
            annotation.set_opacity(0.52)
            annotation.update()
        scale = min(1.6, 1200 / max(page.rect.width, page.rect.height))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
        return image.tobytes("png"), bool(matches)


def _split_page(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]
    line_words = [line.split() for line in lines]
    words = [word for line in line_words for word in line]
    if not words:
        return []
    word_lines = [line_index for line_index, line in enumerate(line_words) for _ in line]
    stride = max(1, chunk_words - overlap_words)
    chunks = []
    for start in range(0, len(words), stride):
        end = min(start + chunk_words, len(words))
        chunk_lines: list[str] = []
        current_line_id = None
        current_words: list[str] = []
        for word_index in range(start, end):
            line_id = word_lines[word_index]
            if current_line_id is not None and line_id != current_line_id:
                chunk_lines.append(" ".join(current_words))
                current_words = []
            current_line_id = line_id
            current_words.append(words[word_index])
        if current_words:
            chunk_lines.append(" ".join(current_words))
        chunk = "\n".join(chunk_lines)
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def extract_passages(
    content: bytes,
    file_name: str,
    *,
    max_pages: int = 500,
    chunk_words: int = 180,
    overlap_words: int = 40,
) -> list[Passage]:
    if PurePath(file_name).suffix.lower() != ".pdf" or not content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a PDF")
    if chunk_words < 20 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Chunk size must be at least 20 words and overlap must be smaller than the chunk")

    try:
        pdf = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValueError("Could not open this PDF") from exc

    try:
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")
        if pdf.page_count == 0:
            raise ValueError("This PDF contains no pages")
        if pdf.page_count > max_pages:
            raise ValueError(f"This PDF has {pdf.page_count} pages; the limit is {max_pages}")

        passages = []
        for page_index, page in enumerate(pdf, start=1):
            page_text = _reading_order(page)
            for chunk_index, chunk in enumerate(_split_page(page_text, chunk_words, overlap_words), start=1):
                passages.append(Passage(
                    passage_id=f"{file_name}:{page_index}:{chunk_index}",
                    file_name=file_name,
                    page_number=page_index,
                    text=chunk,
                ))
        if not passages:
            raise ValueError("No embedded text was found. Scanned PDFs need OCR before indexing.")
        return passages
    finally:
        pdf.close()
