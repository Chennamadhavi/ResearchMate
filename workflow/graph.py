"""LangGraph multi-agent orchestration for ResearchMate."""

from __future__ import annotations

import json
import os
from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agents.evidence_verifier import VerificationReport, verify_claims
from agents.gap_detector import GapDetectionOutput, detect_research_gaps
from agents.literature_writer import save_markdown_report, write_literature_review
from agents.paper_analyzer import analyze_all_papers
from agents.research_synthesizer import (
    SynthesisOutput,
    build_synthesis_dataframe,
    synthesize_research,
)
from database.vector_store import PaperVectorStore
from processing.ocr_processor import OCRError, is_tesseract_available, run_ocr_on_document
from processing.pdf_reader import PDFProcessingError, process_pdf_batch
from processing.text_chunker import chunk_paper_collection
from processing.zip_handler import ZipExtractionError, extract_pdfs_from_zip
from utils.llm_client import GeminiAPIError, GeminiClient
from visualization.citation_graph import build_citation_graph
from workflow.state import ResearchMateState


class _RevisionPayload(BaseModel):
    """Structured revision output returned during the verification-revision loop."""

    revised_synthesis: SynthesisOutput
    revised_gaps: GapDetectionOutput


def _append_log(state: ResearchMateState, message: str) -> list[str]:
    logs = list(state.get("progress_log") or [])
    logs.append(message)
    return logs


def build_workflow(
    llm_client: GeminiClient | None = None,
    vector_store: PaperVectorStore | None = None,
    progress_callback: Callable[[str], None] | None = None,
):
    """Compile the ResearchMate LangGraph StateGraph with verification retry loop."""

    def _emit(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    def _get_llm(state: ResearchMateState) -> GeminiClient:
        if llm_client is not None:
            return llm_client
        return GeminiClient(
            api_key=state.get("api_key"),
            model=state.get("gemini_model"),
        )

    def _get_store(state: ResearchMateState) -> PaperVectorStore:
        if vector_store is not None:
            return vector_store
        collection_name = state.get("vector_collection_name")
        return PaperVectorStore(collection_name=collection_name)

    # Keep a single store instance per graph run if none injected
    runtime_store: dict[str, PaperVectorStore] = {}

    def _resolve_store(state: ResearchMateState) -> PaperVectorStore:
        if vector_store is not None:
            return vector_store
        if "store" not in runtime_store:
            runtime_store["store"] = _get_store(state)
        return runtime_store["store"]

    def pdf_processing_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Processing uploaded PDFs / ZIP archive and indexing chunks...")
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])

        try:
            pdfs = list(state.get("uploaded_pdfs") or [])
            zip_bytes = state.get("zip_bytes")
            if zip_bytes is not None:
                pdfs = extract_pdfs_from_zip(
                    zip_bytes,
                    archive_name=state.get("zip_filename") or "upload.zip",
                )

            documents, batch_errors = process_pdf_batch(pdfs)
            enable_ocr = bool(state.get("enable_ocr", False))
            progress_log = list(state.get("progress_log") or [])

            if enable_ocr and any(doc.extraction_status == "ocr_required" for doc in documents):
                ocr_client = None
                if not is_tesseract_available() or llm_client is not None:
                    try:
                        ocr_client = _get_llm(state)
                    except GeminiAPIError:
                        ocr_client = None

                updated_docs = []
                for pdf_item, doc in zip(pdfs, documents):
                    if doc.extraction_status == "ocr_required":
                        _emit(f"Running OCR on scanned PDF '{doc.filename}'...")
                        ocr_doc = run_ocr_on_document(
                            pdf_bytes=pdf_item.content,
                            document=doc,
                            llm_client=ocr_client,
                            progress_callback=_emit,
                        )
                        updated_docs.append(ocr_doc)
                        if ocr_doc.extraction_status == "ok":
                            progress_log.append(
                                f"OCR succeeded on '{ocr_doc.filename}' via {ocr_doc.ocr_engine} "
                                f"({ocr_doc.total_chars} chars)."
                            )
                    else:
                        updated_docs.append(doc)
                documents = updated_docs
                batch_errors = [
                    w
                    for d in documents
                    if d.extraction_status != "ok"
                    for w in d.warnings
                ]

            for doc in documents:
                warnings.extend(doc.warnings)

            if batch_errors:
                errors.extend(batch_errors)
                return {
                    "documents": documents,
                    "errors": errors,
                    "warnings": warnings,
                    "status": "failed",
                    "progress_log": progress_log
                    + ["PDF processing halted due to unreadable or OCR-required PDFs."],
                }

            chunks = chunk_paper_collection(documents)
            store = _resolve_store(state)
            indexed_count = store.index_chunks(chunks)

            return {
                "uploaded_pdfs": pdfs,
                "documents": documents,
                "chunks": chunks,
                "indexed_chunk_count": indexed_count,
                "vector_collection_name": store.collection_name,
                "warnings": warnings,
                "status": "running",
                "progress_log": progress_log
                + [
                    f"Extracted {len(documents)} readable PDF(s) and indexed {indexed_count} chunks."
                ],
            }
        except (ZipExtractionError, PDFProcessingError, OCRError, ValueError, Exception) as exc:
            errors.append(str(exc))
            return {
                "errors": errors,
                "warnings": warnings,
                "status": "failed",
                "progress_log": _append_log(state, f"PDF processing failed: {exc}"),
            }

    def paper_analyzer_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Agent 1 (Paper Analyzer): Extracting structured evidence from each paper...")
        try:
            client = _get_llm(state)
            analyses = analyze_all_papers(
                documents=state.get("documents") or [],
                project_theme=state.get("project_theme") or "",
                llm_client=client,
            )
            warnings = list(state.get("warnings") or [])
            off_theme = [a.paper_id for a in analyses if not a.is_relevant_to_theme]
            if off_theme:
                warnings.append(
                    f"Paper(s) {', '.join(off_theme)} appear unrelated or tangential to the project theme."
                )
            return {
                "paper_analyses": analyses,
                "warnings": warnings,
                "progress_log": _append_log(
                    state, f"Agent 1 analyzed {len(analyses)} paper(s)."
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            errors = list(state.get("errors") or [])
            errors.append(f"Paper Analyzer failed: {exc}")
            return {
                "errors": errors,
                "status": "failed",
                "progress_log": _append_log(state, f"Agent 1 failed: {exc}"),
            }

    def research_synthesizer_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Agent 2 (Research Synthesizer): Building comparative synthesis matrix...")
        try:
            client = _get_llm(state)
            synthesis, df = synthesize_research(
                papers=state.get("paper_analyses") or [],
                project_theme=state.get("project_theme") or "",
                llm_client=client,
            )
            return {
                "synthesis": synthesis,
                "synthesis_records": df.to_dict(orient="records"),
                "progress_log": _append_log(
                    state,
                    f"Agent 2 synthesized {len(synthesis.matrix_rows)} comparison row(s).",
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            errors = list(state.get("errors") or [])
            errors.append(f"Research Synthesizer failed: {exc}")
            return {
                "errors": errors,
                "status": "failed",
                "progress_log": _append_log(state, f"Agent 2 failed: {exc}"),
            }

    def gap_detector_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Agent 3 (Research Gap Detector): Identifying evidence-backed gaps...")
        try:
            client = _get_llm(state)
            synthesis = state.get("synthesis")
            if synthesis is None:
                raise ValueError("Missing synthesis output for Gap Detector.")
            gaps = detect_research_gaps(
                papers=state.get("paper_analyses") or [],
                synthesis=synthesis,
                project_theme=state.get("project_theme") or "",
                llm_client=client,
            )
            return {
                "gaps": gaps,
                "progress_log": _append_log(
                    state, f"Agent 3 identified {len(gaps.gaps)} potential gap(s)."
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            errors = list(state.get("errors") or [])
            errors.append(f"Research Gap Detector failed: {exc}")
            return {
                "errors": errors,
                "status": "failed",
                "progress_log": _append_log(state, f"Agent 3 failed: {exc}"),
            }

    def evidence_verification_node(state: ResearchMateState) -> ResearchMateState:
        attempt = int(state.get("verification_retries") or 0) + 1
        _emit(f"Agent 4 (Evidence Verifier): Auditing claims against source chunks (attempt {attempt})...")
        try:
            client = _get_llm(state)
            store = _resolve_store(state)
            synthesis = state.get("synthesis")
            gaps = state.get("gaps")
            if synthesis is None or gaps is None:
                raise ValueError("Missing synthesis or gap output for verification.")

            report = verify_claims(
                papers=state.get("paper_analyses") or [],
                synthesis=synthesis,
                gaps=gaps,
                documents=state.get("documents") or [],
                vector_store=store,
                project_theme=state.get("project_theme") or "",
                llm_client=client,
                attempt_number=attempt,
            )
            return {
                "verification_report": report,
                "progress_log": _append_log(
                    state,
                    f"Agent 4 (attempt {attempt}): {report.verified_count} verified, "
                    f"{report.partially_supported_count} partial, "
                    f"{report.unsupported_count} unsupported, "
                    f"{report.needs_review_count} needs review.",
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            errors = list(state.get("errors") or [])
            errors.append(f"Evidence Verifier failed: {exc}")
            return {
                "errors": errors,
                "status": "failed",
                "progress_log": _append_log(state, f"Agent 4 failed: {exc}"),
            }

    def revise_claims_node(state: ResearchMateState) -> ResearchMateState:
        retries = int(state.get("verification_retries") or 0) + 1
        _emit(f"Revising synthesis and gaps based on verification feedback (revision {retries})...")
        try:
            client = _get_llm(state)
            report = state.get("verification_report")
            synthesis = state.get("synthesis")
            gaps = state.get("gaps")
            if report is None or synthesis is None or gaps is None:
                raise ValueError("Missing state objects for claim revision.")

            revision_prompt = (
                "Revise the synthesis and research gaps below strictly according to the "
                "verification feedback. Qualify PARTIALLY_SUPPORTED claims, and remove or "
                "explicitly mark UNSUPPORTED claims as not established.\n\n"
                f"Revision Instructions:\n{json.dumps(report.revision_instructions, indent=2)}\n\n"
                f"Current Synthesis:\n{synthesis.model_dump_json(indent=2)}\n\n"
                f"Current Gaps:\n{gaps.model_dump_json(indent=2)}"
            )
            revised = client.generate_structured(
                prompt=revision_prompt,
                schema=_RevisionPayload,
                system_instruction=(
                    "You are revising academic synthesis and gap outputs to eliminate "
                    "unsupported claims and qualify partial claims strictly using verified evidence."
                ),
                temperature=0.1,
            )
            df = build_synthesis_dataframe(revised.revised_synthesis)
            return {
                "synthesis": revised.revised_synthesis,
                "synthesis_records": df.to_dict(orient="records"),
                "gaps": revised.revised_gaps,
                "verification_retries": retries,
                "progress_log": _append_log(
                    state, f"Completed revision cycle {retries} for flagged claims."
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            # Do not crash silently; increment retry count and proceed with explicit warning
            warnings = list(state.get("warnings") or [])
            warnings.append(f"Automatic claim revision {retries} encountered an error: {exc}")
            return {
                "warnings": warnings,
                "verification_retries": retries,
                "progress_log": _append_log(state, f"Claim revision {retries} skipped due to error: {exc}"),
            }

    def literature_writer_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Agent 5 (Literature Review Writer): Drafting 12-section Markdown chapter...")
        try:
            client = _get_llm(state)
            synthesis = state.get("synthesis")
            gaps = state.get("gaps")
            report = state.get("verification_report") or VerificationReport()
            if synthesis is None or gaps is None:
                raise ValueError("Missing synthesis or gaps for Literature Writer.")

            markdown, citation_map, ieee_refs = write_literature_review(
                papers=state.get("paper_analyses") or [],
                synthesis=synthesis,
                gaps=gaps,
                verification=report,
                project_theme=state.get("project_theme") or "",
                llm_client=client,
            )
            return {
                "literature_review_md": markdown,
                "ieee_citation_map": citation_map,
                "ieee_references": ieee_refs,
                "progress_log": _append_log(
                    state,
                    f"Agent 5 drafted literature review ({len(markdown)} chars) with {len(ieee_refs)} IEEE references.",
                ),
            }
        except (GeminiAPIError, Exception) as exc:
            errors = list(state.get("errors") or [])
            errors.append(f"Literature Review Writer failed: {exc}")
            return {
                "errors": errors,
                "status": "failed",
                "progress_log": _append_log(state, f"Agent 5 failed: {exc}"),
            }

    def citation_graph_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Generating directed citation relationship graph...")
        try:
            output_dir = state.get("output_dir") or "outputs"
            html_path = os.path.join(output_dir, "citation_graph.html")
            _, graph_result = build_citation_graph(
                papers=state.get("paper_analyses") or [],
                output_html_path=html_path,
            )
            return {
                "citation_graph": graph_result,
                "progress_log": _append_log(
                    state,
                    f"Built citation graph: {graph_result.node_count} node(s), "
                    f"{graph_result.edge_count} verified edge(s), "
                    f"{len(graph_result.unverified_candidates)} unverified candidate(s).",
                ),
            }
        except Exception as exc:
            warnings = list(state.get("warnings") or [])
            warnings.append(f"Citation graph generation warning: {exc}")
            return {
                "warnings": warnings,
                "progress_log": _append_log(state, f"Citation graph encountered warning: {exc}"),
            }

    def final_report_node(state: ResearchMateState) -> ResearchMateState:
        _emit("Saving final Markdown literature review report...")
        output_dir = state.get("output_dir") or "outputs"
        md = state.get("literature_review_md") or ""
        saved_path = ""
        if md:
            saved_path = save_markdown_report(
                markdown_content=md,
                project_theme=state.get("project_theme") or "literature_review",
                output_dir=output_dir,
            )
        return {
            "saved_report_path": saved_path,
            "status": "completed" if not state.get("errors") else "failed",
            "progress_log": _append_log(
                state,
                f"Final report ready{f' at {saved_path}' if saved_path else ''}.",
            ),
        }

    def _route_after_processing(state: ResearchMateState) -> Literal["continue", "stop"]:
        return "stop" if state.get("status") == "failed" or state.get("errors") else "continue"

    def _route_after_agent(state: ResearchMateState) -> Literal["continue", "stop"]:
        return "stop" if state.get("status") == "failed" or state.get("errors") else "continue"

    def _route_after_verification(
        state: ResearchMateState,
    ) -> Literal["revise", "proceed", "stop"]:
        if state.get("status") == "failed" or state.get("errors"):
            return "stop"
        report = state.get("verification_report")
        retries = int(state.get("verification_retries") or 0)
        max_retries = int(state.get("max_verification_retries") if state.get("max_verification_retries") is not None else 2)
        if report and report.needs_revision and retries < max_retries:
            return "revise"
        return "proceed"

    builder = StateGraph(ResearchMateState)
    builder.add_node("pdf_processing", pdf_processing_node)
    builder.add_node("paper_analyzer", paper_analyzer_node)
    builder.add_node("research_synthesizer", research_synthesizer_node)
    builder.add_node("gap_detector", gap_detector_node)
    builder.add_node("evidence_verification", evidence_verification_node)
    builder.add_node("revise_claims", revise_claims_node)
    builder.add_node("literature_writer", literature_writer_node)
    builder.add_node("citation_graph_gen", citation_graph_node)
    builder.add_node("final_report", final_report_node)

    builder.add_edge(START, "pdf_processing")
    builder.add_conditional_edges(
        "pdf_processing",
        _route_after_processing,
        {"continue": "paper_analyzer", "stop": END},
    )
    builder.add_conditional_edges(
        "paper_analyzer",
        _route_after_agent,
        {"continue": "research_synthesizer", "stop": END},
    )
    builder.add_conditional_edges(
        "research_synthesizer",
        _route_after_agent,
        {"continue": "gap_detector", "stop": END},
    )
    builder.add_conditional_edges(
        "gap_detector",
        _route_after_agent,
        {"continue": "evidence_verification", "stop": END},
    )
    builder.add_conditional_edges(
        "evidence_verification",
        _route_after_verification,
        {
            "revise": "revise_claims",
            "proceed": "literature_writer",
            "stop": END,
        },
    )
    builder.add_edge("revise_claims", "evidence_verification")
    builder.add_conditional_edges(
        "literature_writer",
        _route_after_agent,
        {"continue": "citation_graph_gen", "stop": END},
    )
    builder.add_edge("citation_graph_gen", "final_report")
    builder.add_edge("final_report", END)

    return builder.compile()
