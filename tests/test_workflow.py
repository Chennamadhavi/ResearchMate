"""End-to-end LangGraph workflow tests covering retries, API failures, and safe exits."""

from __future__ import annotations

from typing import Any

import pymupdf

from agents.evidence_verifier import VerifiedClaim
from agents.gap_detector import GapDetectionOutput, ResearchGap
from agents.paper_analyzer import PaperAnalysis
from agents.research_synthesizer import PaperMatrixRow, SynthesisOutput
from processing.zip_handler import UploadedPDFBytes
from utils.llm_client import GeminiAPIError
from workflow.graph import build_workflow


def _make_pdf(title: str, body: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), f"{title}\n\n{body}", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


class MockVectorStore:
    """Offline mock ChromaDB store for workflow state-machine testing."""

    collection_name = "test_collection"

    def __init__(self) -> None:
        self.chunks = []

    def index_chunks(self, chunks) -> int:
        self.chunks = list(chunks)
        return len(self.chunks)

    def query(self, query_text: str, top_k: int = 3, paper_id: str | None = None):
        hits = []
        for c in self.chunks:
            if paper_id and c.paper_id != paper_id:
                continue
            hits.append(
                {
                    "text": c.text,
                    "paper_id": c.paper_id,
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "section": c.section,
                    "similarity": 0.9,
                }
            )
            if len(hits) >= top_k:
                break
        return hits


class SequencedFakeGemini:
    """Mock Gemini client supporting multi-agent flow and retry loop counting."""

    def __init__(
        self,
        always_unsupported: bool = False,
        fail_on_call: int | None = None,
    ) -> None:
        self.always_unsupported = always_unsupported
        self.fail_on_call = fail_on_call
        self.call_count = 0
        self.verify_calls = 0

    def generate_structured(self, prompt: str, schema: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        if self.fail_on_call and self.call_count == self.fail_on_call:
            raise GeminiAPIError("Simulated 429 RESOURCE_EXHAUSTED Gemini API failure.")

        name = schema.__name__
        if name == "PaperAnalysis":
            return PaperAnalysis(
                paper_id="P1",
                filename="p.pdf",
                title="Road Crack Detection Study",
                authors=["A. Author"],
                publication_year="2023",
                venue="IEEE Access",
                dataset="RDD2022",
                experimental_results="Achieved 86.0% F1-score on RDD2022.",
                key_findings=["CNN outperforms baseline SVM."],
                limitations=["Daytime images only."],
            )
        if name == "SynthesisOutput":
            return SynthesisOutput(
                matrix_rows=[
                    PaperMatrixRow(paper_id="P1", title="Study 1", dataset="RDD2022"),
                    PaperMatrixRow(paper_id="P2", title="Study 2", dataset="RDD2022"),
                    PaperMatrixRow(paper_id="P3", title="Study 3", dataset="RDD2022"),
                ],
                common_research_trends=["Deep CNNs dominate."],
                overall_observations="Consistent focus on real-time road damage detection.",
            )
        if name == "GapDetectionOutput":
            return GapDetectionOutput(
                repeated_limitations=["Daytime only"],
                gaps=[
                    ResearchGap(
                        gap_id="G1",
                        title="Low-light generalization",
                        category="Explicitly reported limitation",
                        gap_description="Limited night evaluation within the reviewed collection.",
                        supporting_papers=["P1"],
                        why_it_matters="Safety critical at night.",
                        possible_research_direction="Collect night benchmarks.",
                    )
                ],
            )
        if name == "LLMVerificationBatch" or name == "_LLMVerificationBatch":
            self.verify_calls += 1
            status = "UNSUPPORTED" if (self.always_unsupported or self.verify_calls == 1) else "VERIFIED"
            return schema(
                claims=[
                    VerifiedClaim(
                        claim_id="C1",
                        claim="Achieved 86.0% F1-score on RDD2022.",
                        source_paper="P1",
                        page_number="1",
                        evidence_snippet="Achieved 86.0% F1-score on RDD2022.",
                        status=status,
                        rationale="Checked against chunk.",
                        recommended_action="Proceed" if status == "VERIFIED" else "Revise claim.",
                    )
                ],
                summary=f"Verification pass {self.verify_calls}",
            )
        if name == "_RevisionPayload":
            return schema(
                revised_synthesis=SynthesisOutput(
                    matrix_rows=[PaperMatrixRow(paper_id="P1", title="Study 1", dataset="RDD2022")],
                    common_research_trends=["Deep CNNs dominate (revised)."],
                ),
                revised_gaps=GapDetectionOutput(),
            )
        raise AssertionError(f"Unexpected schema requested: {name}")

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        return (
            "# Chapter 2: Literature Review\n\n"
            "## 2. Introduction\nFormal academic synthesis [1], [2], [3].\n\n"
            "## 12. IEEE-Style References\n[1] A. Author, \"Study 1,\" IEEE, 2023."
        )

    def generate_structured_multimodal(self, parts: list[Any], schema: Any, **kwargs: Any) -> Any:
        from processing.ocr_processor import OCRPageTranscription

        return schema(
            pages=[
                OCRPageTranscription(
                    page_number=1,
                    text=(
                        "Abstract\n"
                        "This scanned study evaluates YOLOv8 on the RDD2022 dataset achieving "
                        "86.0% F1-score for automated road damage detection across urban highways "
                        "with low-latency edge deployment.\n\n"
                        "Methodology\n"
                        "We apply multi-scale feature pyramid fusion and data augmentation on "
                        "annotated asphalt imagery collected across varied weather conditions."
                    ),
                )
            ]
        )


def _three_valid_uploads() -> list[UploadedPDFBytes]:
    pdfs = []
    for i in range(1, 4):
        content = _make_pdf(
            f"Road Damage Study {i}",
            (
                "Abstract\n"
                "This study evaluates YOLOv8 on the RDD2022 dataset achieving 86.0% F1-score "
                "across urban asphalt roads under varied weather conditions.\n\n"
                "Methodology\n"
                "We train an anchor-free object detector with multi-scale feature fusion and "
                "evaluate precision, recall, and inference latency on edge hardware."
            ),
        )
        pdfs.append(UploadedPDFBytes(filename=f"paper_{i}.pdf", content=content, size_bytes=len(content)))
    return pdfs


def test_workflow_executes_verification_revision_loop_and_completes(tmp_path) -> None:
    fake_llm = SequencedFakeGemini(always_unsupported=False)
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": _three_valid_uploads(),
            "max_verification_retries": 2,
            "verification_retries": 0,
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "completed"
    assert not result.get("errors")
    assert fake_llm.verify_calls == 2  # First failed -> revised -> second passed
    assert result["verification_retries"] == 1
    assert result["citation_graph"].node_count == 3
    assert result["saved_report_path"]


def test_workflow_stops_at_max_verification_retry_limit(tmp_path) -> None:
    fake_llm = SequencedFakeGemini(always_unsupported=True)
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": _three_valid_uploads(),
            "max_verification_retries": 2,
            "verification_retries": 0,
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "completed"
    assert result["verification_retries"] == 2
    assert fake_llm.verify_calls == 3  # Initial verify + 2 retry verifications


def test_workflow_handles_gemini_api_failure_safely(tmp_path) -> None:
    fake_llm = SequencedFakeGemini(fail_on_call=2)
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": _three_valid_uploads(),
            "max_verification_retries": 1,
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "failed"
    assert any("429" in err or "Gemini" in err for err in result["errors"])


def test_workflow_halts_safely_on_fewer_than_three_papers(tmp_path) -> None:
    fake_llm = SequencedFakeGemini()
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": _three_valid_uploads()[:2],
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "failed"
    assert any("At least 3" in err for err in result["errors"])
    assert fake_llm.call_count == 0


def test_workflow_halts_safely_on_scanned_ocr_pdf(tmp_path) -> None:
    from tests.test_pdf_reader import _make_scanned_image_only_pdf_bytes

    fake_llm = SequencedFakeGemini()
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    uploads = _three_valid_uploads()
    scanned_bytes = _make_scanned_image_only_pdf_bytes()
    uploads[2] = UploadedPDFBytes(
        filename="scanned_paper.pdf",
        content=scanned_bytes,
        size_bytes=len(scanned_bytes),
    )

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": uploads,
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "failed"
    assert any("OCR is required" in err for err in result["errors"])
    assert fake_llm.call_count == 0


def test_workflow_recovers_scanned_pdf_when_enable_ocr_true(tmp_path) -> None:
    from tests.test_pdf_reader import _make_scanned_image_only_pdf_bytes

    fake_llm = SequencedFakeGemini(always_unsupported=False)
    fake_store = MockVectorStore()
    wf = build_workflow(llm_client=fake_llm, vector_store=fake_store)

    uploads = _three_valid_uploads()
    scanned_bytes = _make_scanned_image_only_pdf_bytes()
    uploads[2] = UploadedPDFBytes(
        filename="RAG_scanned.pdf",
        content=scanned_bytes,
        size_bytes=len(scanned_bytes),
    )

    result = wf.invoke(
        {
            "project_theme": "AI-Based Road Damage Detection Using Deep Learning",
            "uploaded_pdfs": uploads,
            "enable_ocr": True,
            "max_verification_retries": 2,
            "verification_retries": 0,
            "output_dir": str(tmp_path),
            "errors": [],
            "warnings": [],
            "progress_log": [],
        }
    )

    assert result["status"] == "completed"
    assert not result.get("errors")
    assert result["documents"][2].ocr_applied is True
    assert result["documents"][2].extraction_status == "ok"
    assert len(result["paper_analyses"]) == 3


def test_streamlit_ui_renders_and_navigates() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("ResearchMate" in t.value for t in at.title)

    # Click "Start Analysis" button on Home page -> navigates to Upload Research Papers
    start_btns = [b for b in at.button if b.label == "Start Analysis"]
    assert start_btns
    start_btns[0].click().run()
    assert not at.exception
    assert any("Upload Research Papers" in t.value for t in at.title)

    # Populate synthetic workflow result in session_state and verify all remaining pages render cleanly
    from agents.evidence_verifier import VerificationReport, VerifiedClaim
    from agents.gap_detector import GapDetectionOutput, ResearchGap
    from agents.paper_analyzer import EvidenceSnippet, PaperAnalysis
    from agents.research_synthesizer import PaperMatrixRow, SynthesisOutput
    from processing.pdf_reader import PaperDocument
    from visualization.citation_graph import CitationGraphResult

    p1 = PaperAnalysis(
        paper_id="P1",
        filename="p1.pdf",
        title="Road Crack Study",
        authors=["Alice Smith"],
        publication_year="2023",
        venue="IEEE Access",
        dataset="RDD2022",
        evidence_snippets=[EvidenceSnippet(field="dataset", page_number=1, snippet="RDD2022")],
    )
    at.session_state["rm_result"] = {
        "status": "completed",
        "documents": [PaperDocument(paper_id="P1", filename="p1.pdf", page_count=3, extraction_status="ok")],
        "paper_analyses": [p1],
        "indexed_chunk_count": 5,
        "progress_log": ["Completed test pipeline"],
        "warnings": [],
        "errors": [],
        "synthesis": SynthesisOutput(
            matrix_rows=[PaperMatrixRow(paper_id="P1", title="Road Crack Study", dataset="RDD2022")],
            common_research_trends=["CNN detectors"],
            overall_observations="Consistent focus.",
        ),
        "synthesis_records": [{"Paper ID": "P1", "Title": "Road Crack Study", "Dataset": "RDD2022"}],
        "gaps": GapDetectionOutput(
            gaps=[
                ResearchGap(
                    gap_id="G1",
                    title="Nighttime Evaluation",
                    category="Explicitly reported limitation",
                    gap_description="Daytime only within reviewed collection.",
                    supporting_papers=["P1"],
                    why_it_matters="Night safety.",
                    possible_research_direction="Thermal fusion.",
                )
            ]
        ),
        "verification_report": VerificationReport(
            attempt_number=1,
            claims=[
                VerifiedClaim(
                    claim_id="C1",
                    claim="Uses RDD2022",
                    source_paper="P1",
                    page_number="1",
                    evidence_snippet="RDD2022",
                    status="VERIFIED",
                )
            ],
            verified_count=1,
            summary="All verified.",
        ),
        "citation_graph": CitationGraphResult(node_count=1, edge_count=0, html_content="<html></html>"),
        "literature_review_md": "# Literature Review\n\n## 12. IEEE-Style References\n- [1] A. Smith, 2023.",
        "ieee_references": ['[1] A. Smith, "Road Crack Study," *IEEE Access*, 2023.'],
    }
    for page_label in [
        "3. Analysis Dashboard",
        "4. Comparative Analysis",
        "5. Research Gaps",
        "6. Evidence Verification",
        "7. Citation Graph",
        "8. Final Literature Review",
    ]:
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception, f"Exception on page {page_label}: {at.exception}"


