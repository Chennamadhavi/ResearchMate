"""Section-aware overlapping text chunker preserving paper and page metadata."""

from __future__ import annotations

import re
from typing import Sequence

from pydantic import BaseModel, Field

from processing.pdf_reader import PaperDocument

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Abstract", re.compile(r"^(?:\d+[\.\)]\s*)?abstract\b", re.IGNORECASE)),
    ("Introduction", re.compile(r"^(?:[ivx\d]+[\.\)]\s*)?introduction\b", re.IGNORECASE)),
    (
        "Related Work",
        re.compile(
            r"^(?:[ivx\d]+[\.\)]\s*)?(?:related\s+work|literature\s+review|background)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Methodology",
        re.compile(
            r"^(?:[ivx\d]+[\.\)]\s*)?(?:methodology|methods?|proposed\s+(?:method|approach|system|framework|architecture)|materials\s+and\s+methods)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Dataset",
        re.compile(
            r"^(?:[ivx\d]+[\.\)]\s*)?(?:dataset|data\s+collection|experimental\s+setup)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Results",
        re.compile(
            r"^(?:[ivx\d]+[\.\)]\s*)?(?:experiments?(?:\s+and\s+results)?|results(?:\s+and\s+discussion)?|evaluation|performance\s+analysis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Discussion",
        re.compile(r"^(?:[ivx\d]+[\.\)]\s*)?discussion\b", re.IGNORECASE),
    ),
    (
        "Limitations",
        re.compile(r"^(?:[ivx\d]+[\.\)]\s*)?limitations?(?:\s+and\s+future\s+work)?\b", re.IGNORECASE),
    ),
    (
        "Conclusion",
        re.compile(
            r"^(?:[ivx\d]+[\.\)]\s*)?(?:conclusions?(?:\s+and\s+future\s+(?:work|scope))?|summary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "References",
        re.compile(r"^(?:[ivx\d]+[\.\)]\s*)?(?:references|bibliography)\b", re.IGNORECASE),
    ),
]


class TextChunk(BaseModel):
    """A single text chunk with full provenance metadata for ChromaDB storage."""

    chunk_id: str
    paper_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    section: str = "Body"
    chunk_index: int = Field(..., ge=0)
    text: str


def _detect_section_heading(line: str) -> str | None:
    """Detect whether a short line matches a standard academic section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    # Headings typically do not end with sentence punctuation
    if stripped.endswith((".", ",", ";")):
        return None
    for section_name, pattern in SECTION_PATTERNS:
        if pattern.match(stripped):
            return section_name
    return None


def _split_text_with_overlap(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping windows preferring paragraph/sentence boundaries."""
    if not text.strip():
        return []
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must be strictly greater than chunk_overlap.")

    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, newline, or sentence boundary
            window = cleaned[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("\n"),
                window.rfind(" "),
            )
            if split_pos > chunk_size // 3:
                end = start + split_pos + 1

        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_paper_document(
    document: PaperDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split a ``PaperDocument`` into section-tagged, page-preserving chunks."""
    if document.extraction_status != "ok":
        return []

    chunks: list[TextChunk] = []
    current_section = "Front Matter"
    global_idx = 0

    for page in document.pages:
        if not page.text.strip():
            continue

        # Segment page text whenever a section heading appears so section metadata is accurate
        segments: list[tuple[str, list[str]]] = []
        active_lines: list[str] = []

        for line in page.text.splitlines():
            detected = _detect_section_heading(line)
            if detected:
                if active_lines:
                    segments.append((current_section, active_lines))
                    active_lines = []
                current_section = detected
            active_lines.append(line)

        if active_lines:
            segments.append((current_section, active_lines))

        for seg_section, seg_lines in segments:
            seg_text = "\n".join(seg_lines).strip()
            if not seg_text:
                continue
            for piece in _split_text_with_overlap(
                seg_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ):
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document.paper_id}_p{page.page_number}_c{global_idx}",
                        paper_id=document.paper_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        section=seg_section,
                        chunk_index=global_idx,
                        text=piece,
                    )
                )
                global_idx += 1

    return chunks


def chunk_paper_collection(
    documents: Sequence[PaperDocument],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk all readable papers in a collection."""
    all_chunks: list[TextChunk] = []
    for doc in documents:
        if doc.extraction_status == "ok":
            all_chunks.extend(
                chunk_paper_document(
                    doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            )
    return all_chunks
