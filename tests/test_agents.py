"""Unit tests for all 5 specialized agents, citations, and citation graph."""

from __future__ import annotations

from typing import Any

import pytest

from agents.evidence_verifier import VerificationReport, VerifiedClaim, verify_claims
from agents.gap_detector import GapDetectionOutput, GapEvidence, ResearchGap, detect_research_gaps
from agents.literature_writer import write_literature_review
from agents.paper_analyzer import EvidenceSnippet, PaperAnalysis, analyze_paper
from agents.research_synthesizer import PaperMatrixRow, SynthesisOutput, synthesize_research
from processing.pdf_reader import PageContent, PaperDocument
from utils.citations import build_ieee_reference_list, format_ieee_reference
from visualization.citation_graph import build_citation_graph


class FakeGeminiClient:
    """Deterministic fake Gemini client returning schema-compliant outputs."""

    def __init__(self, handler):
        self._handler = handler

    def generate_structured(self, prompt: str, schema: Any, **kwargs: Any) -> Any:
        return self._handler("structured", prompt, schema)

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        return self._handler("text", prompt, str)


class FakeVectorStore:
    """In-memory deterministic stand-in for PaperVectorStore during offline unit tests."""

    def __init__(self, chunks_by_paper: dict[str, list[dict[str, Any]]]):
        self._chunks_by_paper = chunks_by_paper

    def query(self, query_text: str, top_k: int = 5, paper_id: str | None = None):
        if paper_id and paper_id in self._chunks_by_paper:
            return self._chunks_by_paper[paper_id][:top_k]
        merged = []
        for items in self._chunks_by_paper.values():
            merged.extend(items)
        return merged[:top_k]


def _sample_doc(pid: str = "P1", text: str = "Uses YOLOv8 with 91.5% F1-score.") -> PaperDocument:
    return PaperDocument(
        paper_id=pid,
        filename=f"{pid}.pdf",
        page_count=4,
        pages=[PageContent(page_number=1, text=text, char_count=len(text), image_count=0)],
        full_text=f"[Page 1]\n{text}",
        total_chars=len(text),
        extraction_status="ok",
    )


def test_missing_dataset_and_missing_year_safe_failure() -> None:
    def _handler(kind, prompt, schema):
        return PaperAnalysis(
            paper_id="WRONG_ID",
            filename="wrong.pdf",
            title="Road Crack Segmentation Without Metadata",
            authors=["Alice Smith"],
            publication_year="Not reported",
            venue="Not reported",
            research_objective="Segment road cracks.",
            problem_statement="Manual road inspection is slow.",
            methodology="Encoder-decoder CNN.",
            algorithms_and_techniques=["U-Net"],
            dataset="Not reported",
            evaluation_metrics=["IoU"],
            experimental_results="IoU of 0.78 reported.",
            key_findings=["U-Net detects hairline cracks."],
            limitations=["Dataset details omitted."],
            future_research_scope=["Benchmark on public datasets."],
            evidence_snippets=[EvidenceSnippet(field="results", page_number=1, snippet="IoU 0.78")],
            is_relevant_to_theme=True,
        )

    analysis = analyze_paper(
        _sample_doc("P1", "Encoder-decoder CNN achieved IoU 0.78."),
        project_theme="Road Damage Detection",
        llm_client=FakeGeminiClient(_handler),
    )

    assert analysis.paper_id == "P1"
    assert analysis.filename == "P1.pdf"
    assert analysis.publication_year == "Not reported"
    assert "does not provide sufficient evidence to identify the dataset" in analysis.dataset

    ieee = format_ieee_reference(analysis, 1)
    assert "A. Smith" in ieee
    assert "Year Not Reported." in ieee


def test_unrelated_paper_flagged_transparently() -> None:
    def _handler(kind, prompt, schema):
        return PaperAnalysis(
            paper_id="P2",
            filename="quantum.pdf",
            title="Quantum Key Distribution Over Fiber Links",
            authors=["Bob Lee"],
            publication_year="2023",
            venue="IEEE Photonics Journal",
            dataset="Simulated photon channel",
            is_relevant_to_theme=False,
            relevance_note="Paper focuses on quantum cryptography, unrelated to road damage detection.",
        )

    p2 = analyze_paper(
        _sample_doc("P2", "Quantum key distribution achieves 1.2 Mbps secure key rate."),
        project_theme="AI-Based Road Damage Detection Using Deep Learning",
        llm_client=FakeGeminiClient(_handler),
    )
    assert p2.is_relevant_to_theme is False
    assert "unrelated" in p2.relevance_note.lower()


def test_synthesizer_adds_comparability_warning_for_different_datasets() -> None:
    p1 = PaperAnalysis(
        paper_id="P1",
        filename="p1.pdf",
        title="Paper One",
        dataset="RDD2022",
        evaluation_metrics=["mAP@0.5"],
        experimental_results="0.74 mAP",
    )
    p2 = PaperAnalysis(
        paper_id="P2",
        filename="p2.pdf",
        title="Paper Two",
        dataset="Crack500",
        evaluation_metrics=["F1-score"],
        experimental_results="0.89 F1",
    )
    p3 = PaperAnalysis(
        paper_id="P3",
        filename="p3.pdf",
        title="Paper Three",
        dataset="Not reported. The uploaded paper does not provide sufficient evidence to identify the dataset used.",
        is_relevant_to_theme=False,
    )

    def _handler(kind, prompt, schema):
        return SynthesisOutput(
            matrix_rows=[
                PaperMatrixRow(paper_id="P1", title="Paper One", dataset="RDD2022"),
                PaperMatrixRow(paper_id="P2", title="Paper Two", dataset="Crack500"),
                PaperMatrixRow(paper_id="P3", title="Paper Three", dataset="Not reported"),
            ],
            common_research_trends=["CNN detectors dominate road damage studies."],
            differences_between_approaches=["P1 performs object detection; P2 performs segmentation."],
            overall_observations="Direct metric ranking is invalid due to differing benchmarks.",
        )

    synthesis, df = synthesize_research([p1, p2, p3], "Road Damage Detection", FakeGeminiClient(_handler))
    assert len(df) == 3
    assert any("different datasets" in w.lower() for w in synthesis.comparability_warnings)
    assert any("not reported" in w.lower() for w in synthesis.comparability_warnings)
    assert any("unrelated" in w.lower() or "tangential" in w.lower() for w in synthesis.comparability_warnings)


def test_gap_detector_qualifies_universal_claims() -> None:
    p1 = PaperAnalysis(paper_id="P1", filename="p1.pdf", title="Paper One")
    synth = SynthesisOutput(matrix_rows=[PaperMatrixRow(paper_id="P1", title="Paper One")])

    def _handler(kind, prompt, schema):
        return GapDetectionOutput(
            repeated_limitations=["Daytime-only datasets"],
            gaps=[
                ResearchGap(
                    gap_id="G1",
                    title="Nighttime Evaluation Gap",
                    category="Cross-paper observation",
                    gap_description="Never been explored with thermal imaging under night rain.",
                    supporting_papers=["P1", "INVALID_P99"],
                    supporting_evidence=[GapEvidence(paper_id="P1", page_number=3, snippet="Daytime images only.")],
                    why_it_matters="Nighttime accidents need robust detection.",
                    possible_research_direction="Evaluate multimodal RGB-thermal fusion.",
                    evidence_strength="High",
                )
            ],
        )

    gaps = detect_research_gaps([p1], synth, "Road Damage Detection", FakeGeminiClient(_handler))
    assert "reviewed collection" in gaps.collection_scope_disclaimer.lower()
    assert "never been explored" not in gaps.gaps[0].gap_description.lower()
    assert gaps.gaps[0].supporting_papers == ["P1"]


def test_evidence_verifier_catches_unsupported_numerical_claim() -> None:
    p1 = PaperAnalysis(
        paper_id="P1",
        filename="p1.pdf",
        title="YOLOv8 Road Damage",
        dataset="RDD2022",
        experimental_results="Achieved 99.9% accuracy on RDD2022.",  # 99.9% is NOT in source text!
    )
    doc1 = _sample_doc("P1", "Our YOLOv8 model achieved 74.2% F1-score on the RDD2022 dataset.")
    synth = SynthesisOutput(common_research_trends=["YOLO architectures are common."])
    gaps = GapDetectionOutput()

    store = FakeVectorStore(
        {
            "P1": [
                {
                    "text": "Our YOLOv8 model achieved 74.2% F1-score on the RDD2022 dataset.",
                    "paper_id": "P1",
                    "filename": "P1.pdf",
                    "page_number": 1,
                    "section": "Results",
                    "similarity": 0.89,
                }
            ]
        }
    )

    def _handler(kind, prompt, schema):
        # Even if LLM mistakenly returned VERIFIED for C1, deterministic numeric check catches 99.9%
        return schema(
            claims=[
                VerifiedClaim(
                    claim_id="C1",
                    claim="Paper P1 reports 99.9% accuracy.",
                    source_paper="P1",
                    page_number="1",
                    evidence_snippet="74.2% F1-score",
                    status="VERIFIED",
                    rationale="Matches paper.",
                ),
                VerifiedClaim(
                    claim_id="C2",
                    claim="Paper P1 uses RDD2022.",
                    source_paper="P1",
                    page_number="1",
                    evidence_snippet="on the RDD2022 dataset",
                    status="VERIFIED",
                    rationale="Supported.",
                ),
            ],
            summary="Checked claims.",
        )

    report = verify_claims(
        papers=[p1],
        synthesis=synth,
        gaps=gaps,
        documents=[doc1],
        vector_store=store,
        project_theme="Road Damage Detection",
        llm_client=FakeGeminiClient(_handler),
        attempt_number=1,
    )
    assert report.unsupported_count == 1
    assert report.needs_revision is True
    assert report.claims[0].status == "UNSUPPORTED"
    assert "99.9" in report.claims[0].rationale


def test_citation_graph_verified_and_unverified_relationships() -> None:
    p1 = PaperAnalysis(
        paper_id="P1",
        filename="p1.pdf",
        title="Deep Pavement Crack Detection Using Residual Networks",
        authors=["John Doe", "Jane Roe"],
        publication_year="2021",
        references=[],
    )
    p2 = PaperAnalysis(
        paper_id="P2",
        filename="p2.pdf",
        title="Real-Time Pothole Localization With Edge YOLO",
        authors=["Alice Kumar"],
        publication_year="2023",
        references=[
            # Exact match to P1 -> creates verified directed edge P2 -> P1
            '[1] J. Doe and J. Roe, "Deep Pavement Crack Detection Using Residual Networks," IEEE, 2021.',
            # Ambiguous partial match to P3 -> must NOT create edge; recorded as unverified
            '[2] M. Patel, "Survey of Road Sensors and Monitoring," 2022.',
        ],
    )
    p3 = PaperAnalysis(
        paper_id="P3",
        filename="p3.pdf",
        title="Comprehensive Survey of Road Surface Monitoring and Damage Detection",
        authors=["Mohan Patel"],
        publication_year="2022",
        references=[
            '[1] J. Doe and J. Roe, "Deep Pavement Crack Detection Using Residual Networks," IEEE, 2021.',
        ],
    )

    graph, result = build_citation_graph([p1, p2, p3])
    assert result.node_count == 3
    assert result.edge_count == 2
    assert graph.has_edge("P2", "P1")
    assert graph.has_edge("P3", "P1")
    assert not graph.has_edge("P2", "P3")
    assert result.highly_referenced_papers == ["P1"]
    assert any(u.candidate_cited_paper_id == "P3" and u.status == "Unverified" for u in result.unverified_candidates)
    assert "<html" in result.html_content.lower()


def test_literature_writer_appends_ieee_references() -> None:
    papers = [
        PaperAnalysis(
            paper_id="P1",
            filename="p1.pdf",
            title="Road Crack Detection",
            authors=["Alice Brown"],
            publication_year="2022",
            venue="IEEE Access",
        ),
        PaperAnalysis(
            paper_id="P2",
            filename="p2.pdf",
            title="Pothole Segmentation",
            authors=["Bob Green"],
            publication_year="2023",
            venue="Sensors",
        ),
        PaperAnalysis(
            paper_id="P3",
            filename="p3.pdf",
            title="Transformer Road Inspection",
            authors=["Carol White"],
            publication_year="2024",
            venue="IEEE Trans. ITS",
        ),
    ]
    _, refs = build_ieee_reference_list(papers)
    assert len(refs) == 3
    assert refs[0].startswith("[1] A. Brown")

    def _handler(kind, prompt, schema):
        return "# Chapter 2: Literature Review\n\n## 2. Introduction\nFormal academic text [1], [2], [3]."

    md, cmap, out_refs = write_literature_review(
        papers=papers,
        synthesis=SynthesisOutput(),
        gaps=GapDetectionOutput(),
        verification=VerificationReport(),
        project_theme="Road Damage Detection",
        llm_client=FakeGeminiClient(_handler),
    )
    assert cmap == {"P1": 1, "P2": 2, "P3": 3}
    assert len(out_refs) == 3
    assert "## 12. IEEE-Style References" in md
