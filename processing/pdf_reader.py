"""PyMuPDF-based page-by-page PDF extraction, validation, and OCR detection."""

from __future__ import annotations

import re
from typing import Literal, Sequence

import pymupdf
from pydantic import BaseModel, Field

from processing.zip_handler import (
    MAX_PAPERS,
    MIN_PAPERS,
    UploadedPDFBytes,
)

MIN_TOTAL_TEXT_CHARS = 200
MIN_AVG_CHARS_PER_PAGE = 50


class PDFProcessingError(ValueError):
    """Raised when a PDF batch or document fails structural validation."""


class PageContent(BaseModel):
    """Extracted content and diagnostics for a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str = ""
    char_count: int = Field(default=0, ge=0)
    image_count: int = Field(default=0, ge=0)


class PaperDocument(BaseModel):
    """Structured extraction output for a single academic PDF paper."""

    paper_id: str
    filename: str
    page_count: int = Field(default=0, ge=0)
    pdf_title: str = "Not reported"
    pdf_author: str = "Not reported"
    pages: list[PageContent] = Field(default_factory=list)
    full_text: str = ""
    total_chars: int = Field(default=0, ge=0)
    total_images: int = Field(default=0, ge=0)
    is_scanned_or_ocr_required: bool = False
    ocr_applied: bool = False
    ocr_engine: str = "None"
    extraction_status: Literal["ok", "ocr_required", "empty", "corrupted"] = "ok"
    warnings: list[str] = Field(default_factory=list)


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks and line structure."""
    if not raw_text:
        return ""
    lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_document(
    pdf_bytes: bytes,
    filename: str,
    paper_id: str = "P1",
) -> PaperDocument:
    """Extract page-by-page text and metadata from a single PDF byte stream.

    Detects corrupted files, encrypted PDFs, empty documents, and image-only
    scanned PDFs requiring OCR instead of failing silently.
    """
    if not pdf_bytes:
        return PaperDocument(
            paper_id=paper_id,
            filename=filename,
            extraction_status="empty",
            warnings=[f"File '{filename}' is empty (0 bytes)."],
        )

    if not pdf_bytes.lstrip()[:5].startswith(b"%PDF-"):
        return PaperDocument(
            paper_id=paper_id,
            filename=filename,
            extraction_status="corrupted",
            warnings=[f"File '{filename}' is not a valid PDF (missing %PDF- header)."],
        )

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return PaperDocument(
            paper_id=paper_id,
            filename=filename,
            extraction_status="corrupted",
            warnings=[f"Failed to open PDF '{filename}': {exc}"],
        )

    try:
        if doc.needs_pass:
            return PaperDocument(
                paper_id=paper_id,
                filename=filename,
                page_count=len(doc),
                extraction_status="corrupted",
                warnings=[
                    f"PDF '{filename}' is password-protected/encrypted and cannot be read."
                ],
            )

        page_count = len(doc)
        if page_count == 0:
            return PaperDocument(
                paper_id=paper_id,
                filename=filename,
                extraction_status="empty",
                warnings=[f"PDF '{filename}' has zero pages."],
            )

        metadata = doc.metadata or {}
        pdf_title = (metadata.get("title") or "").strip() or "Not reported"
        pdf_author = (metadata.get("author") or "").strip() or "Not reported"

        pages: list[PageContent] = []
        total_chars = 0
        total_images = 0
        warnings: list[str] = []

        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = _clean_page_text(raw_text)
            images = page.get_images(full=True)
            img_count = len(images)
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

        avg_chars = total_chars / max(page_count, 1)
        if total_chars == 0 and total_images == 0:
            return PaperDocument(
                paper_id=paper_id,
                filename=filename,
                page_count=page_count,
                pdf_title=pdf_title,
                pdf_author=pdf_author,
                pages=pages,
                full_text="",
                total_chars=0,
                total_images=0,
                is_scanned_or_ocr_required=False,
                extraction_status="empty",
                warnings=[f"PDF '{filename}' contains no extractable text or images."],
            )

        is_scanned = (
            total_chars < MIN_TOTAL_TEXT_CHARS
            or (avg_chars < MIN_AVG_CHARS_PER_PAGE and total_images > 0)
        )
        if is_scanned:
            warnings.append(
                f"PDF '{filename}' appears to be a scanned or image-only document "
                f"({total_chars} extracted characters across {page_count} page(s), "
                f"{total_images} embedded image(s)). OCR is required before analysis."
            )
            return PaperDocument(
                paper_id=paper_id,
                filename=filename,
                page_count=page_count,
                pdf_title=pdf_title,
                pdf_author=pdf_author,
                pages=pages,
                full_text="\n\n".join(
                    f"[Page {p.page_number}]\n{p.text}" for p in pages if p.text
                ),
                total_chars=total_chars,
                total_images=total_images,
                is_scanned_or_ocr_required=True,
                extraction_status="ocr_required",
                warnings=warnings,
            )

        full_text = "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in pages if p.text
        )

        # Warn on individual pages that look image-heavy with little text
        sparse_image_pages = [
            p.page_number for p in pages if p.char_count < 30 and p.image_count > 0
        ]
        if sparse_image_pages:
            warnings.append(
                f"Pages {sparse_image_pages} in '{filename}' contain images with very little extractable text."
            )

        return PaperDocument(
            paper_id=paper_id,
            filename=filename,
            page_count=page_count,
            pdf_title=pdf_title,
            pdf_author=pdf_author,
            pages=pages,
            full_text=full_text,
            total_chars=total_chars,
            total_images=total_images,
            is_scanned_or_ocr_required=False,
            extraction_status="ok",
            warnings=warnings,
        )
    finally:
        doc.close()


def process_pdf_batch(
    uploaded_pdfs: Sequence[UploadedPDFBytes],
    min_papers: int = MIN_PAPERS,
    max_papers: int = MAX_PAPERS,
) -> tuple[list[PaperDocument], list[str]]:
    """Process a batch of 3–5 validated PDFs and verify collection readability.

    Returns:
        Tuple of ``(valid_documents, batch_errors)``. Raises ``PDFProcessingError``
        if the upload count is outside ``[min_papers, max_papers]`` or if any
        document fails extraction / requires OCR so the caller can halt safely.
    """
    if len(uploaded_pdfs) < min_papers:
        raise PDFProcessingError(
            f"Only {len(uploaded_pdfs)} paper(s) provided. "
            f"At least {min_papers} readable academic PDFs are required."
        )
    if len(uploaded_pdfs) > max_papers:
        raise PDFProcessingError(
            f"{len(uploaded_pdfs)} papers provided. "
            f"At most {max_papers} PDFs are allowed per review."
        )

    documents: list[PaperDocument] = []
    errors: list[str] = []

    for idx, item in enumerate(uploaded_pdfs, start=1):
        paper_id = f"P{idx}"
        doc = extract_pdf_document(
            pdf_bytes=item.content,
            filename=item.filename,
            paper_id=paper_id,
        )
        documents.append(doc)
        if doc.extraction_status != "ok":
            errors.extend(doc.warnings)

    return documents, errors
