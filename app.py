"""ResearchMate — AI Academic Paper Literature Review Synthesizer (Streamlit App)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from processing.ocr_processor import is_tesseract_available, run_ocr_on_document
from processing.pdf_reader import extract_pdf_document
from processing.zip_handler import (
    MAX_PAPERS,
    MIN_PAPERS,
    UploadedPDFBytes,
    ZipExtractionError,
    extract_pdfs_from_zip,
    validate_uploaded_pdf_files,
)
from utils.llm_client import GeminiAPIError, GeminiClient
from workflow.graph import build_workflow

load_dotenv()

PAGES = [
    "1. Home",
    "2. Upload Research Papers",
    "3. Analysis Dashboard",
    "4. Comparative Analysis",
    "5. Research Gaps",
    "6. Evidence Verification",
    "7. Citation Graph",
    "8. Final Literature Review",
]


def _init_session_state() -> None:
    if "pending_page" in st.session_state:
        target = st.session_state.pop("pending_page")
        st.session_state["current_page"] = target
        st.session_state["nav_radio"] = target
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = PAGES[0]
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = st.session_state["current_page"]
    if "rm_result" not in st.session_state:
        st.session_state["rm_result"] = None
    if "rm_theme" not in st.session_state:
        st.session_state["rm_theme"] = ""
    if "rm_edited_md" not in st.session_state:
        st.session_state["rm_edited_md"] = ""


def _navigate_to(page_name: str) -> None:
    st.session_state["pending_page"] = page_name
    st.rerun()


def _has_env_api_key() -> bool:
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    return bool(key and key != "your_gemini_api_key_here")


def _render_sidebar() -> tuple[str | None, str, int]:
    with st.sidebar:
        st.title("ResearchMate")
        st.caption("Multi-Agent Academic Literature Review Synthesizer")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_radio",
        )
        st.session_state["current_page"] = selected_page

        st.divider()
        st.subheader("Configuration")
        if _has_env_api_key():
            st.success("Gemini API Key: Loaded from environment (.env)")
            api_key_override = st.text_input(
                "Override API Key (optional)",
                type="password",
                help="Leave blank to use GEMINI_API_KEY from .env",
            ).strip() or None
        else:
            st.warning("GEMINI_API_KEY not found in .env")
            api_key_override = st.text_input(
                "Enter Gemini API Key",
                type="password",
                help="Stored only in memory for this session; never written to disk or shown.",
            ).strip() or None

        model_name = st.selectbox(
            "Gemini Model",
            options=[
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.5-pro",
                "gemini-2.0-flash",
            ],
            index=0,
            help="Automatically falls back to alternate Gemini models if the selected model experiences a 503/429 spike.",
        )
        max_retries = st.slider(
            "Max Verification Retries",
            min_value=0,
            max_value=3,
            value=int(os.getenv("MAX_VERIFICATION_RETRIES", "2")),
        )

        st.divider()
        st.info(
            "Privacy Notice: Extracted text from uploaded PDFs is sent to the "
            "Google Gemini API for analysis, synthesis, verification, and writing."
        )

    return api_key_override, model_name, max_retries


def _render_home_page() -> None:
    st.title("ResearchMate: AI Literature Review Synthesizer")
    st.markdown(
        """
        **ResearchMate** helps final-year engineering students, postgraduate researchers,
        and project guides transform **3 to 5 academic research papers** into an
        evidence-verified, publication-ready literature review chapter.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Supported Papers", "3 – 5 PDFs")
    with col2:
        st.metric("AI Agents", "5 Specialized Agents")
    with col3:
        st.metric("Citation Style", "IEEE + Interactive Graph")

    st.subheader("How It Works")
    st.markdown(
        """
        1. **Upload Papers & Theme:** Upload 3–5 PDF papers (or a single ZIP archive) and enter your research topic.
        2. **PDF Processing & Vector Indexing:** PyMuPDF extracts page-level text, detects scanned PDFs requiring OCR, chunks content with section metadata, and indexes embeddings in ChromaDB (`all-MiniLM-L6-v2`).
        3. **Agent 1 — Paper Analyzer:** Extracts structured Pydantic-validated metadata, methods, datasets, metrics, results, limitations, and page-grounded snippets (marking missing items as *Not reported*).
        4. **Agent 2 — Research Synthesizer:** Builds a Pandas comparative synthesis matrix and highlights trends, differences, and metric comparability warnings.
        5. **Agent 3 — Research Gap Detector:** Identifies collection-scoped limitations and potential research gaps with supporting papers and page evidence.
        6. **Agent 4 — Evidence Verifier:** Audits claims against ChromaDB chunks and source text inside a bounded LangGraph verification-revision loop.
        7. **Agent 5 — Literature Review Writer & Citation Graph:** Generates a 12-section academic Markdown chapter with IEEE references and an interactive NetworkX/PyVis citation graph.
        """
    )

    st.divider()
    if st.button("Start Analysis", type="primary", use_container_width=False):
        _navigate_to(PAGES[1])


def _render_upload_page(
    api_key_override: str | None,
    model_name: str,
    max_retries: int,
) -> None:
    st.title("Upload Research Papers")
    st.write(
        "Provide **3 to 5 readable PDF papers** (directly or inside a single ZIP archive) "
        "along with your project or capstone theme."
    )

    project_theme = st.text_input(
        "Research / Capstone Project Theme",
        value=st.session_state.get("rm_theme", ""),
        placeholder="e.g., AI-Based Road Damage Detection Using Deep Learning",
    )

    upload_mode = st.radio(
        "Upload Format",
        options=["Multiple PDF Files (3–5)", "Single ZIP Archive (containing 3–5 PDFs)"],
        horizontal=True,
    )

    validated_pdfs: list[UploadedPDFBytes] = []
    validation_error: str | None = None

    if upload_mode.startswith("Multiple PDF"):
        uploaded_files = st.file_uploader(
            "Select 3 to 5 Academic Papers (.pdf)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            raw_tuples = [(f.name, f.getvalue()) for f in uploaded_files]
            try:
                validated_pdfs = validate_uploaded_pdf_files(
                    raw_tuples, min_papers=MIN_PAPERS, max_papers=MAX_PAPERS
                )
            except ValueError as exc:
                validation_error = str(exc)
    else:
        uploaded_zip = st.file_uploader(
            "Select ZIP Archive (.zip) containing 3 to 5 PDFs",
            type=["zip"],
            accept_multiple_files=False,
        )
        if uploaded_zip is not None:
            try:
                validated_pdfs = extract_pdfs_from_zip(
                    uploaded_zip.getvalue(),
                    archive_name=uploaded_zip.name,
                    min_papers=MIN_PAPERS,
                    max_papers=MAX_PAPERS,
                )
            except ZipExtractionError as exc:
                validation_error = str(exc)

    if validation_error:
        st.error(validation_error)

    enable_ocr = st.checkbox(
        "Enable Automatic OCR for Scanned / Image-Only PDFs",
        value=True,
        help=(
            "Uses local Tesseract OCR if installed, otherwise falls back to "
            "Gemini Vision OCR to transcribe scanned PDF pages automatically."
        ),
    )

    preflight_errors: list[str] = []
    ocr_candidates: list[tuple[UploadedPDFBytes, Any]] = []
    if validated_pdfs:
        st.subheader("Validated Paper Queue")
        queue_rows = []
        for idx, item in enumerate(validated_pdfs, start=1):
            pid = f"P{idx}"
            preview_doc = extract_pdf_document(item.content, item.filename, paper_id=pid)
            if preview_doc.extraction_status == "ocr_required" and enable_ocr:
                status_label = "OCR Required (Auto-OCR enabled)"
                ocr_candidates.append((item, preview_doc))
            else:
                status_label = {
                    "ok": "Readable",
                    "ocr_required": "OCR Required (Scanned/Image-only)",
                    "empty": "Empty (0 pages / no text)",
                    "corrupted": "Corrupted / Encrypted",
                }.get(preview_doc.extraction_status, preview_doc.extraction_status)

                if preview_doc.extraction_status != "ok":
                    preflight_errors.extend(preview_doc.warnings)

            queue_rows.append(
                {
                    "Paper ID": pid,
                    "Filename": item.filename,
                    "Size (KB)": round(item.size_bytes / 1024, 1),
                    "Pages": preview_doc.page_count,
                    "Extracted Chars": preview_doc.total_chars,
                    "Status": status_label,
                }
            )
        st.dataframe(pd.DataFrame(queue_rows), use_container_width=True, hide_index=True)

        if ocr_candidates:
            ocr_mode_note = (
                "Local Tesseract OCR" if is_tesseract_available() else "Gemini Vision OCR"
            )
            st.info(
                f"{len(ocr_candidates)} scanned PDF(s) detected and queued for automatic "
                f"OCR via **{ocr_mode_note}**."
            )
            if st.button("Preview OCR Extraction Now"):
                try:
                    preview_client = None
                    if not is_tesseract_available():
                        preview_client = GeminiClient(api_key=api_key_override, model=model_name)
                    for item, doc in ocr_candidates:
                        with st.status(f"Running OCR on {item.filename}...", expanded=True) as ocr_status:
                            ocr_doc = run_ocr_on_document(
                                pdf_bytes=item.content,
                                document=doc,
                                llm_client=preview_client,
                                progress_callback=ocr_status.write,
                            )
                            ocr_status.update(
                                label=(
                                    f"OCR complete for {ocr_doc.filename}: "
                                    f"{ocr_doc.total_chars} chars ({ocr_doc.ocr_engine})"
                                ),
                                state="complete" if ocr_doc.extraction_status == "ok" else "error",
                            )
                        with st.expander(
                            f"OCR Preview: {ocr_doc.filename} — {ocr_doc.total_chars} chars ({ocr_doc.ocr_engine})",
                            expanded=False,
                        ):
                            st.text(ocr_doc.full_text[:3000])
                except (GeminiAPIError, Exception) as exc:
                    st.error(f"OCR Preview failed: {exc}")

        if preflight_errors:
            for err in preflight_errors:
                st.error(err)
            st.info(
                "Tip: Replace 0-page/corrupted PDFs (or enable Automatic OCR for scanned PDFs) "
                "before starting the review."
            )

    ready_to_run = bool(
        validated_pdfs
        and not validation_error
        and not preflight_errors
        and project_theme.strip()
        and (_has_env_api_key() or api_key_override)
    )

    if not (_has_env_api_key() or api_key_override):
        st.warning("Configure GEMINI_API_KEY in .env or in the sidebar to run the multi-agent workflow.")

    if st.button("Run Multi-Agent Literature Review", type="primary", disabled=not ready_to_run):
        st.session_state["rm_theme"] = project_theme.strip()
        with st.status("Executing ResearchMate LangGraph Pipeline...", expanded=True) as status_box:
            def _progress_cb(msg: str) -> None:
                status_box.write(msg)

            workflow = build_workflow(progress_callback=_progress_cb)
            initial_state = {
                "project_theme": project_theme.strip(),
                "uploaded_pdfs": validated_pdfs,
                "api_key": api_key_override,
                "gemini_model": model_name,
                "enable_ocr": enable_ocr,
                "max_verification_retries": max_retries,
                "verification_retries": 0,
                "output_dir": "outputs",
                "errors": [],
                "warnings": [],
                "progress_log": [],
            }
            result = workflow.invoke(initial_state)
            st.session_state["rm_result"] = result
            st.session_state["rm_edited_md"] = result.get("literature_review_md", "")

            if result.get("errors"):
                status_box.update(label="Pipeline halted with errors", state="error")
                for err in result["errors"]:
                    st.error(err)
            else:
                status_box.update(label="Literature review complete!", state="complete")
                st.success("All agents completed. Navigate to the Analysis Dashboard or Final Literature Review.")


def _require_result() -> dict[str, Any] | None:
    result = st.session_state.get("rm_result")
    if not result:
        st.info("No analysis has been run yet. Go to **2. Upload Research Papers** to start.")
        if st.button("Go to Upload Page"):
            _navigate_to(PAGES[1])
        return None
    return result


def _render_dashboard_page() -> None:
    st.title("Analysis Dashboard")
    result = _require_result()
    if not result:
        return

    docs = result.get("documents") or []
    analyses = result.get("paper_analyses") or []
    warnings = result.get("warnings") or []
    errors = result.get("errors") or []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Papers Processed", len([d for d in docs if d.extraction_status == "ok"]))
    c2.metric("Papers Analyzed", len(analyses))
    c3.metric("Indexed Chunks", result.get("indexed_chunk_count", 0))
    c4.metric("Workflow Status", str(result.get("status", "unknown")).upper())

    if errors:
        for err in errors:
            st.error(err)
    if warnings:
        with st.expander(f"Warnings & Notices ({len(warnings)})", expanded=True):
            for w in warnings:
                st.warning(w)

    with st.expander("Execution Progress Log", expanded=False):
        for step in result.get("progress_log") or []:
            st.write(f"- {step}")

    st.subheader("Individual Paper Summaries")
    for paper in analyses:
        rel_badge = "Relevant" if paper.is_relevant_to_theme else "Off-Theme / Unrelated"
        with st.expander(f"{paper.paper_id}: {paper.title} ({paper.publication_year}) — {rel_badge}", expanded=True):
            st.caption(f"File: `{paper.filename}` | Venue: {paper.venue} | Authors: {', '.join(paper.authors)}")
            if not paper.is_relevant_to_theme:
                st.warning(f"Theme Relevance Note: {paper.relevance_note}")
            st.markdown(f"**Research Objective:** {paper.research_objective}")
            st.markdown(f"**Problem Statement:** {paper.problem_statement}")
            st.markdown(f"**Methodology:** {paper.methodology}")
            st.markdown(f"**Algorithms & Techniques:** {', '.join(paper.algorithms_and_techniques)}")
            st.markdown(f"**Dataset:** {paper.dataset}")
            st.markdown(f"**Evaluation Metrics:** {', '.join(paper.evaluation_metrics)}")
            st.markdown(f"**Experimental Results:** {paper.experimental_results}")
            st.markdown("**Key Findings:**")
            for item in paper.key_findings:
                st.write(f"- {item}")
            st.markdown("**Limitations:**")
            for lim in paper.limitations:
                st.write(f"- {lim}")
            if paper.evidence_snippets:
                with st.expander("Source Evidence Snippets"):
                    for ev in paper.evidence_snippets:
                        st.markdown(f"- **[{ev.field} | Page {ev.page_number}]** \"{ev.snippet}\"")


def _render_comparative_page() -> None:
    st.title("Comparative Analysis")
    result = _require_result()
    if not result:
        return

    synthesis = result.get("synthesis")
    records = result.get("synthesis_records") or []
    if not synthesis:
        st.warning("Comparative synthesis is not available.")
        return

    if synthesis.comparability_warnings:
        for warn in synthesis.comparability_warnings:
            st.warning(warn)

    st.subheader("Comparative Synthesis Matrix")
    df = pd.DataFrame(records)
    st.dataframe(df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Common Research Trends")
        for trend in synthesis.common_research_trends:
            st.write(f"- {trend}")

        st.subheader("Methodological Strengths")
        for s in synthesis.methodological_strengths:
            st.write(f"- {s}")

    with col_b:
        st.subheader("Differences Between Approaches")
        for diff in synthesis.differences_between_approaches:
            st.write(f"- {diff}")

        st.subheader("Methodological Weaknesses")
        for w in synthesis.methodological_weaknesses:
            st.write(f"- {w}")

    st.subheader("Overall Research Observations")
    st.write(synthesis.overall_observations)


def _render_gaps_page() -> None:
    st.title("Identified Limitations & Research Gaps")
    result = _require_result()
    if not result:
        return

    gaps_out = result.get("gaps")
    if not gaps_out:
        st.warning("Research gap detection results are not available.")
        return

    st.info(gaps_out.collection_scope_disclaimer)

    if gaps_out.repeated_limitations:
        st.subheader("Repeated Limitations Across Collection")
        for lim in gaps_out.repeated_limitations:
            st.write(f"- {lim}")

    categories = [
        "All",
        "Explicitly reported limitation",
        "Cross-paper observation",
        "Inferred potential research opportunity",
    ]
    selected_cat = st.selectbox("Filter by Classification", options=categories)

    st.subheader("Potential Research Gaps")
    for gap in gaps_out.gaps:
        if selected_cat != "All" and gap.category != selected_cat:
            continue
        with st.expander(
            f"[{gap.gap_id}] {gap.title} — {gap.category} (Evidence: {gap.evidence_strength})",
            expanded=True,
        ):
            st.markdown(f"**Description:** {gap.gap_description}")
            st.markdown(f"**Supporting Papers:** {', '.join(gap.supporting_papers) or 'Collection-wide'}")
            st.markdown(f"**Why It Matters:** {gap.why_it_matters}")
            st.markdown(f"**Possible Research Direction:** {gap.possible_research_direction}")
            if gap.supporting_evidence:
                st.markdown("**Supporting Evidence & Page References:**")
                for ev in gap.supporting_evidence:
                    page_label = f"Page {ev.page_number}" if ev.page_number else "Page N/A"
                    st.write(f"- `{ev.paper_id}` ({page_label}): \"{ev.snippet}\"")


def _render_verification_page() -> None:
    st.title("Evidence Verification Audit")
    result = _require_result()
    if not result:
        return

    report = result.get("verification_report")
    if not report:
        st.warning("Evidence verification report is not available.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Attempt", report.attempt_number)
    c2.metric("VERIFIED", report.verified_count)
    c3.metric("PARTIAL", report.partially_supported_count)
    c4.metric("UNSUPPORTED", report.unsupported_count)
    c5.metric("NEEDS REVIEW", report.needs_review_count)

    st.write(report.summary)

    table_rows = [
        {
            "Claim ID": c.claim_id,
            "Status": c.status,
            "Source Paper": c.source_paper,
            "Page": c.page_number,
            "Claim": c.claim,
            "Evidence Snippet": c.evidence_snippet,
        }
        for c in report.claims
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader("Detailed Verification Breakdown")
    for c in report.claims:
        badge_fn = {
            "VERIFIED": st.success,
            "PARTIALLY_SUPPORTED": st.warning,
            "UNSUPPORTED": st.error,
            "NEEDS_REVIEW": st.info,
        }.get(c.status, st.info)
        with st.expander(f"[{c.claim_id}] {c.status} — {c.source_paper} (Page {c.page_number})"):
            badge_fn(f"Status: {c.status} | Action: {c.recommended_action}")
            st.markdown(f"**Claim:** {c.claim}")
            st.markdown(f"**Evidence Snippet:** {c.evidence_snippet}")
            st.markdown(f"**Rationale:** {c.rationale}")


def _render_citation_graph_page() -> None:
    st.title("Citation Relationship Graph")
    result = _require_result()
    if not result:
        return

    graph_res = result.get("citation_graph")
    if not graph_res:
        st.warning("Citation graph has not been generated.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Papers (Nodes)", graph_res.node_count)
    c2.metric("Verified Citation Edges", graph_res.edge_count)
    c3.metric(
        "Most Referenced in Collection",
        ", ".join(graph_res.highly_referenced_papers) if graph_res.highly_referenced_papers else "None",
    )

    st.caption(
        "Directed edges point from the citing paper to the cited paper. "
        "Gold nodes indicate the most cited paper(s) within the uploaded collection."
    )
    if graph_res.html_content:
        components.html(graph_res.html_content, height=510, scrolling=False)

    st.subheader("Verified Citation Edges")
    if graph_res.edges:
        st.dataframe(
            pd.DataFrame([e.model_dump() for e in graph_res.edges]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No verified cross-citations were detected among the uploaded papers.")

    if graph_res.unverified_candidates:
        st.subheader("Unverified / Uncertain Citation Matches (Not Drawn as Edges)")
        st.dataframe(
            pd.DataFrame([u.model_dump() for u in graph_res.unverified_candidates]),
            use_container_width=True,
            hide_index=True,
        )


def _render_final_review_page() -> None:
    st.title("Final Literature Review")
    result = _require_result()
    if not result:
        return

    md_text = st.session_state.get("rm_edited_md") or result.get("literature_review_md") or ""
    ieee_refs = result.get("ieee_references") or []
    saved_path = result.get("saved_report_path") or ""

    if not md_text:
        st.warning("No Markdown literature review was generated.")
        return

    if saved_path:
        st.caption(f"Saved server-side copy: `{saved_path}`")

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button(
            label="Download Markdown (.md)",
            data=md_text.encode("utf-8"),
            file_name="ResearchMate_Literature_Review.md",
            mime="text/markdown",
            type="primary",
        )

    tab_preview, tab_edit, tab_refs = st.tabs(
        ["Rendered Literature Review", "Review / Edit Markdown", "IEEE References"]
    )
    with tab_preview:
        st.markdown(md_text)
    with tab_edit:
        updated_md = st.text_area(
            "Edit Literature Review Markdown before downloading",
            value=md_text,
            height=520,
        )
        if updated_md != md_text:
            st.session_state["rm_edited_md"] = updated_md
            st.success("Changes saved in session for download.")
    with tab_refs:
        st.subheader("Verified IEEE-Style References")
        for ref in ieee_refs:
            st.markdown(f"- {ref}")


def main() -> None:
    st.set_page_config(
        page_title="ResearchMate — AI Literature Review Synthesizer",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()
    api_key_override, model_name, max_retries = _render_sidebar()

    page = st.session_state["current_page"]
    if page == PAGES[0]:
        _render_home_page()
    elif page == PAGES[1]:
        _render_upload_page(api_key_override, model_name, max_retries)
    elif page == PAGES[2]:
        _render_dashboard_page()
    elif page == PAGES[3]:
        _render_comparative_page()
    elif page == PAGES[4]:
        _render_gaps_page()
    elif page == PAGES[5]:
        _render_verification_page()
    elif page == PAGES[6]:
        _render_citation_graph_page()
    elif page == PAGES[7]:
        _render_final_review_page()


if __name__ == "__main__":
    main()
