"""Tests for PDF extraction, ZIP validation, OCR detection, and text chunking."""

from __future__ import annotations

import io
import struct
import zipfile
import zlib

import pymupdf
import pytest

from processing.ocr_processor import OCRBatchResponse, OCRPageTranscription, run_ocr_on_document
from processing.pdf_reader import (
    PDFProcessingError,
    extract_pdf_document,
    process_pdf_batch,
)
from processing.text_chunker import chunk_paper_collection, chunk_paper_document
from processing.zip_handler import (
    UploadedPDFBytes,
    ZipExtractionError,
    extract_pdfs_from_zip,
    validate_uploaded_pdf_files,
)


def _make_academic_pdf_bytes(
    title: str,
    body_pages: list[str],
    author: str = "A. Researcher",
) -> bytes:
    """Create a valid multi-page academic PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": author})
    for idx, page_text in enumerate(body_pages):
        page = doc.new_page()
        header = f"{title}\n\n" if idx == 0 else ""
        page.insert_text((50, 60), header + page_text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_tiny_png_bytes() -> bytes:
    """Create a minimal valid 2x2 RGB PNG byte stream without external dependencies."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw_scanlines = b"\x00\xff\x00\x00\x00\xff\x00\x00\xff\x00\x00\x00\xff\x00"
    idat = zlib.compress(raw_scanlines)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_scanned_image_only_pdf_bytes() -> bytes:
    """Create a PDF containing only an embedded raster image and zero text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 300, 300), stream=_make_tiny_png_bytes())
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_upload_three_valid_pdfs() -> None:
    files = []
    for i in range(1, 4):
        pdf = _make_academic_pdf_bytes(
            title=f"Road Damage Detection Paper {i}",
            body_pages=[
                "Abstract\nThis paper evaluates deep learning road crack detection using RDD2022 dataset with 91.2% F1 score.",
                "Methodology\nWe train YOLOv8 on 4,000 road images.\n\nLimitations\nEvaluated only under daytime conditions.",
            ],
        )
        files.append((f"paper_{i}.pdf", pdf))

    validated = validate_uploaded_pdf_files(files)
    assert len(validated) == 3

    docs, errors = process_pdf_batch(validated)
    assert errors == []
    assert len(docs) == 3
    assert all(d.extraction_status == "ok" and d.page_count == 2 for d in docs)

    chunks = chunk_paper_collection(docs)
    assert len(chunks) >= 6
    assert {c.paper_id for c in chunks} == {"P1", "P2", "P3"}


def test_upload_five_valid_pdfs() -> None:
    files = []
    for i in range(1, 6):
        pdf = _make_academic_pdf_bytes(
            title=f"Pavement Crack Analysis Study {i}",
            body_pages=[
                "1. Introduction\nAutomated road inspection reduces manual survey cost significantly across highway networks.",
                "2. Results\nPrecision reached 88.4% and recall reached 85.1% on benchmark test partitions.",
            ],
        )
        files.append((f"study_{i}.pdf", pdf))

    validated = validate_uploaded_pdf_files(files)
    assert len(validated) == 5
    docs, errors = process_pdf_batch(validated)
    assert errors == []
    assert [d.paper_id for d in docs] == ["P1", "P2", "P3", "P4", "P5"]


def test_reject_fewer_than_three_or_more_than_five_pdfs() -> None:
    sample_pdf = _make_academic_pdf_bytes("Paper", ["Abstract\nSufficient academic text content for validation checks."])
    with pytest.raises(ValueError, match="between 3 and 5"):
        validate_uploaded_pdf_files([("p1.pdf", sample_pdf), ("p2.pdf", sample_pdf)])

    with pytest.raises(ValueError, match="Maximum allowed is 5"):
        validate_uploaded_pdf_files([(f"p{i}.pdf", sample_pdf) for i in range(6)])


def test_invalid_pdf_detected_safely() -> None:
    with pytest.raises(ValueError, match="valid PDF header"):
        validate_uploaded_pdf_files(
            [
                ("bad1.pdf", b"not actually a pdf"),
                ("bad2.pdf", b"not actually a pdf"),
                ("bad3.pdf", b"not actually a pdf"),
            ]
        )

    corrupt_doc = extract_pdf_document(b"%PDF-1.4\ncorrupted-binary-body", "corrupt.pdf", "P1")
    assert corrupt_doc.extraction_status == "corrupted"
    assert corrupt_doc.warnings


def test_invalid_zip_and_path_traversal_blocked() -> None:
    with pytest.raises(ZipExtractionError, match="Corrupted or invalid ZIP"):
        extract_pdfs_from_zip(b"NOT_A_ZIP", archive_name="broken.zip")

    sample_pdf = _make_academic_pdf_bytes("Paper", ["Abstract\nRoad damage detection text."])
    traversal_zip = _make_zip_bytes(
        {
            "../../evil.pdf": sample_pdf,
            "p2.pdf": sample_pdf,
            "p3.pdf": sample_pdf,
        }
    )
    with pytest.raises(ZipExtractionError, match="Path traversal"):
        extract_pdfs_from_zip(traversal_zip, archive_name="evil.zip")

    too_few_zip = _make_zip_bytes({"p1.pdf": sample_pdf, "p2.pdf": sample_pdf})
    with pytest.raises(ZipExtractionError, match="At least 3 valid PDF papers"):
        extract_pdfs_from_zip(too_few_zip, archive_name="two_only.zip")


def test_valid_zip_with_three_pdfs_succeeds() -> None:
    p1 = _make_academic_pdf_bytes("Paper 1", ["Abstract\nRoad crack segmentation using U-Net and ResNet backbone."])
    p2 = _make_academic_pdf_bytes("Paper 2", ["Abstract\nPothole detection using YOLOv5 and edge inference."])
    p3 = _make_academic_pdf_bytes("Paper 3", ["Abstract\nTransformer-based pavement distress classification."])

    zip_bytes = _make_zip_bytes(
        {
            "papers/p1.pdf": p1,
            "papers/p2.pdf": p2,
            "__MACOSX/._p1.pdf": b"ignored",
            "papers/p3.pdf": p3,
        }
    )
    extracted = extract_pdfs_from_zip(zip_bytes, archive_name="bundle.zip")
    assert len(extracted) == 3
    assert {item.filename for item in extracted} == {"p1.pdf", "p2.pdf", "p3.pdf"}


def test_scanned_image_only_pdf_flagged_for_ocr() -> None:
    scanned_bytes = _make_scanned_image_only_pdf_bytes()
    good_pdf = _make_academic_pdf_bytes(
        "Readable Paper",
        [
            "Abstract\nThis paper presents an automated road damage detector using convolutional neural networks on urban imagery. "
            "Extensive experiments validate accuracy, precision, and inference latency across multiple road surfaces."
        ],
    )
    batch = [
        UploadedPDFBytes(filename="good1.pdf", content=good_pdf, size_bytes=len(good_pdf)),
        UploadedPDFBytes(filename="good2.pdf", content=good_pdf, size_bytes=len(good_pdf)),
        UploadedPDFBytes(filename="scanned.pdf", content=scanned_bytes, size_bytes=len(scanned_bytes)),
    ]

    docs, errors = process_pdf_batch(batch)
    assert docs[2].is_scanned_or_ocr_required is True
    assert docs[2].extraction_status == "ocr_required"
    assert any("OCR is required" in err for err in errors)


def test_chunk_metadata_preserves_page_and_section() -> None:
    pdf_bytes = _make_academic_pdf_bytes(
        "Chunking Test Paper",
        [
            "Abstract\nWe propose a deep learning approach for crack segmentation on asphalt roads.\n\n"
            "1. Introduction\nRoad infrastructure requires timely inspection to prevent structural failures.",
            "3. Methodology\nOur pipeline combines ResNet-50 feature extraction with multi-scale attention.\n\n"
            "References\n[1] J. Doe, \"Road Crack Detection,\" IEEE Trans. ITS, 2023.",
        ],
    )
    doc = extract_pdf_document(pdf_bytes, "chunk_test.pdf", "P1")
    chunks = chunk_paper_document(doc, chunk_size=220, chunk_overlap=40)
    assert chunks
    assert all(c.paper_id == "P1" and c.filename == "chunk_test.pdf" for c in chunks)
    sections = {c.section for c in chunks}
    assert "Abstract" in sections or "Introduction" in sections
    assert any(c.page_number == 2 for c in chunks)


def test_ocr_processor_recovers_scanned_pdf_via_gemini_vision() -> None:
    class FakeMultimodalOCRClient:
        def generate_structured_multimodal(self, parts, schema, **kwargs):
            return OCRBatchResponse(
                pages=[
                    OCRPageTranscription(
                        page_number=1,
                        text=(
                            "Abstract\n"
                            "This scanned academic paper evaluates Retrieval-Augmented Generation (RAG) "
                            "architectures using dense vector indexing and cross-encoder reranking across "
                            "domain-specific technical benchmarks with 89.4% answer faithfulness."
                        ),
                    )
                ]
            )

    scanned_bytes = _make_scanned_image_only_pdf_bytes()
    doc = extract_pdf_document(scanned_bytes, "RAG_scanned.pdf", "P1")
    assert doc.extraction_status == "ocr_required"

    recovered = run_ocr_on_document(
        pdf_bytes=scanned_bytes,
        document=doc,
        llm_client=FakeMultimodalOCRClient(),
        prefer_tesseract=False,
    )
    assert recovered.extraction_status == "ok"
    assert recovered.ocr_applied is True
    assert recovered.ocr_engine == "gemini-vision"
    assert recovered.is_scanned_or_ocr_required is False
    assert "[Page 1]" in recovered.full_text
    assert recovered.total_chars >= 200
