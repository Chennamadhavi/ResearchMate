"""Typed LangGraph application state for ResearchMate."""

from __future__ import annotations

from typing import Any, TypedDict

from agents.evidence_verifier import VerificationReport
from agents.gap_detector import GapDetectionOutput
from agents.paper_analyzer import PaperAnalysis
from agents.research_synthesizer import SynthesisOutput
from processing.pdf_reader import PaperDocument
from processing.text_chunker import TextChunk
from processing.zip_handler import UploadedPDFBytes
from visualization.citation_graph import CitationGraphResult


class ResearchMateState(TypedDict, total=False):
    """Shared typed state passed across all LangGraph workflow nodes."""

    # Inputs
    project_theme: str
    uploaded_pdfs: list[UploadedPDFBytes]
    zip_bytes: bytes | None
    zip_filename: str | None
    api_key: str | None
    gemini_model: str | None
    enable_ocr: bool
    max_verification_retries: int
    output_dir: str

    # Stage 1: PDF & Vector Indexing
    documents: list[PaperDocument]
    chunks: list[TextChunk]
    indexed_chunk_count: int
    vector_collection_name: str

    # Stage 2-4: Multi-Agent Outputs
    paper_analyses: list[PaperAnalysis]
    synthesis: SynthesisOutput | None
    synthesis_records: list[dict[str, Any]]
    gaps: GapDetectionOutput | None

    # Stage 5: Verification Loop
    verification_report: VerificationReport | None
    verification_retries: int

    # Stage 6-8: Writing, Citation Graph, Final Output
    literature_review_md: str
    ieee_citation_map: dict[str, int]
    ieee_references: list[str]
    citation_graph: CitationGraphResult | None
    saved_report_path: str

    # Diagnostics & Error Handling
    status: str
    progress_log: list[str]
    errors: list[str]
    warnings: list[str]
