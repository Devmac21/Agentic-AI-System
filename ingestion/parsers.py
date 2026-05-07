"""Document parsers: text, PDF, optional OCR for scanned pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class ParsedDocument:
    text: str
    title: Optional[str]
    ocr_used: bool = False


def read_text_file(path: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    return ParsedDocument(text=text, title=path.stem)


def read_pdf(path: Path, ocr_fallback: bool = False) -> ParsedDocument:
    """Extract PDF text with pypdf; optional OCR via pytesseract if empty pages."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    ocr_used = False
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        if (not t.strip()) and ocr_fallback:
            try:
                from pdf2image import convert_from_path
                import pytesseract

                pnum = i + 1
                images = convert_from_path(
                    str(path), first_page=pnum, last_page=pnum
                )
                if images:
                    t = pytesseract.image_to_string(images[0])
                    ocr_used = True
            except Exception:
                t = ""
        parts.append(t)
    title = path.stem
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title)
    return ParsedDocument(text="\n\n".join(parts), title=title, ocr_used=ocr_used)
