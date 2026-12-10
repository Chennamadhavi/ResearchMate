"""OCR fallback module for scanned/image-only PDFs using Tesseract or Gemini Vision."""

from __future__ import annotations

import os
import shutil
from typing import Any, Callable

import pymupdf
from google.genai import types
from pydantic import BaseModel, Field

from processing.pdf_reader import (
    MIN_TOTAL_TEXT_CHARS,
    PageContent,
    PaperDocument,
    _clean_page_text,
)
from utils.llm_client import GeminiAPIError, GeminiClient


class OCRError(RuntimeError):
    """Raised when OCR cannot be completed on a scanned PDF."""


class OCRPageTranscription(BaseModel):
    """Structured OCR transcription for a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str = ""


class OCRBatchResponse(BaseModel):
    """Batch OCR response returned by Gemini Vision."""

    pages: list[OCRPageTranscription] = Field(default_factory=list)


def _find_tessdata_dir() -> str | None:
    """Locate a valid Tesseract tessdata directory if installed on the system."""
    candidates = [
        os.getenv("TESSDATA_PREFIX") or "",
        r"C:\Program Files\Tesseract-OCR\tessdata",
        r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
        "/usr/share/tesseract-ocr/5/tessdata",
        "/usr/share/tesseract-ocr/4.00/tessdata",
        "/usr/share/tessdata",
    ]
    for path in candidates:
        if path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "eng.traineddata")):
            return path
    return None


def is_tesseract_available() -> bool:
    """Return True if Tesseract OCR binary or tessdata is configured locally."""
    if _find_tessdata_dir() is not None:
        return True
    return shutil.which("tesseract") is not None


def ocr_with_tesseract(
    pdf_bytes: bytes,
    document: PaperDocument,
    dpi: int = 200,
    language: str = "eng",
) -> PaperDocument:
    """Run local PyMuPDF/Tesseract OCR page by page on a scanned PDF."""
    tessdata = _find_tessdata_dir()
    if not tessdata:
        raise OCRError("Tesseract tessdata directory (eng.traineddata) was not found.")

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages: list[PageContent] = []
    total_chars = 0
    total_images = 0

    try:
        for idx, page in enumerate(doc, start=1):
            textpage = page.get_textpage_ocr(
                flags=0,
                language=language,
                dpi=dpi,
                full=True,
                tessdata=tessdata,
            )
            cleaned = _clean_page_text(page.get_text("text", textpage=textpage) or "")
            img_count = len(page.get_images(full=True))
            char_count = len(cleaned)
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    char_count=char_count,
                    image_count=img_count,
                )
            )
            total_chars += char_count
            total_images += img_count
    finally:
        doc.close()

    return _finalize_ocr_document(
        document=document,
        pages=pages,
        total_chars=total_chars,
        total_images=total_images,
        engine="tesseract",
    )


def ocr_with_gemini_vision(
    pdf_bytes: bytes,
    document: PaperDocument,
    llm_client: GeminiClient,
    batch_size: int = 2,
    dpi: int = 150,
    progress_callback: Callable[[str], None] | None = None,
) -> PaperDocument:
    """Render scanned PDF pages to PNG via PyMuPDF and transcribe with Gemini Vision."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page_count = len(doc)
    if page_count == 0:
        doc.close()
        raise OCRError(f"PDF '{document.filename}' has zero pages and cannot be OCR'd.")

    transcribed_by_page: dict[int, str] = {}
    image_counts_by_page: dict[int, int] = {}

    try:
        page_images: list[tuple[int, bytes]] = []
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            page_images.append((idx, pix.tobytes("png")))
            image_counts_by_page[idx] = len(page.get_images(full=True))
    finally:
        doc.close()

    system_instruction = (
        "You are an accurate academic OCR transcription engine. "
        "Transcribe ALL readable text verbatim from each provided page image, preserving "
        "section headings, equations/metrics in plain text, tables, and references. "
        "Do NOT summarize, paraphrase, or invent any text not visible on the page."
    )

    for start in range(0, len(page_images), batch_size):
        batch = page_images[start : start + batch_size]
        page_nums = [pnum for pnum, _ in batch]
        if progress_callback:
            progress_callback(
                f"OCR ({document.filename}): transcribing page(s) {page_nums[0]}–{page_nums[-1]} of {page_count}..."
            )

        prompt_parts: list[Any] = [
            (
                f"Transcribe the academic paper '{document.filename}' for page numbers "
                f"{page_nums}. Return JSON matching OCRBatchResponse with the exact "
                "page_number and full verbatim text for each page."
            )
        ]
        for pnum, img_bytes in batch:
            prompt_parts.append(f"--- Page {pnum} Image ---")
            prompt_parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

        response = llm_client.generate_structured_multimodal(
            parts=prompt_parts,
            schema=OCRBatchResponse,
            system_instruction=system_instruction,
            temperature=0.05,
        )
        for item in response.pages:
            if 1 <= item.page_number <= page_count:
                transcribed_by_page[item.page_number] = _clean_page_text(item.text)

    pages: list[PageContent] = []
    total_chars = 0
    total_images = 0
    for idx in range(1, page_count + 1):
        text = transcribed_by_page.get(idx, "")
        char_count = len(text)
        img_count = image_counts_by_page.get(idx, 0)
        pages.append(
            PageContent(
                page_number=idx,
                text=text,
                char_count=char_count,
                image_count=img_count,
            )
        )
        total_chars += char_count
        total_images += img_count

    return _finalize_ocr_document(
        document=document,
        pages=pages,
        total_chars=total_chars,
        total_images=total_images,
        engine="gemini-vision",
    )


def _finalize_ocr_document(
    document: PaperDocument,
    pages: list[PageContent],
    total_chars: int,
    total_images: int,
    engine: str,
) -> PaperDocument:
    """Rebuild ``PaperDocument`` after OCR and check whether sufficient text was recovered."""
    full_text = "\n\n".join(
        f"[Page {p.page_number}]\n{p.text}" for p in pages if p.text
    )
    if total_chars < MIN_TOTAL_TEXT_CHARS:
        return document.model_copy(
            update={
                "pages": pages,
                "full_text": full_text,
                "total_chars": total_chars,
                "total_images": total_images,
                "ocr_applied": True,
                "ocr_engine": engine,
                "extraction_status": "ocr_required",
                "warnings": [
                    f"OCR ({engine}) ran on '{document.filename}', but recovered only "
                    f"{total_chars} characters across {len(pages)} page(s). "
                    "Document remains unreadable."
                ],
            }
        )

    return document.model_copy(
        update={
            "pages": pages,
            "full_text": full_text,
            "total_chars": total_chars,
            "total_images": total_images,
            "is_scanned_or_ocr_required": False,
            "ocr_applied": True,
            "ocr_engine": engine,
            "extraction_status": "ok",
            "warnings": [
                f"Scanned PDF '{document.filename}' was OCR-processed using {engine} "
                f"({total_chars} characters recovered across {len(pages)} page(s))."
            ],
        }
    )


def run_ocr_on_document(
    pdf_bytes: bytes,
    document: PaperDocument,
    llm_client: GeminiClient | None = None,
    prefer_tesseract: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> PaperDocument:
    """Run OCR on an ``ocr_required`` document via local Tesseract or Gemini Vision."""
    if document.extraction_status == "ok":
        return document
    if document.extraction_status in ("empty", "corrupted"):
        raise OCRError(
            f"Cannot run OCR on '{document.filename}' (status: {document.extraction_status})."
        )

    if prefer_tesseract and _find_tessdata_dir() is not None:
        if progress_callback:
            progress_callback(f"Running local Tesseract OCR on '{document.filename}'...")
        return ocr_with_tesseract(pdf_bytes=pdf_bytes, document=document)

    if llm_client is None:
        raise OCRError(
            f"PDF '{document.filename}' requires OCR, but local Tesseract is not installed "
            "and no Gemini client/API key was provided for Gemini Vision OCR."
        )

    return ocr_with_gemini_vision(
        pdf_bytes=pdf_bytes,
        document=document,
        llm_client=llm_client,
        progress_callback=progress_callback,
    )
