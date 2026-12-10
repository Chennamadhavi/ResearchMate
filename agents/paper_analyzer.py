"""Agent 1: Paper Analyzer — structured, page-grounded extraction per paper."""

from __future__ import annotations

import re
from typing import Sequence

from pydantic import BaseModel, Field, field_validator

from processing.pdf_reader import PaperDocument
from utils.llm_client import GeminiClient
from utils.prompts import PAPER_ANALYZER_SYSTEM, PAPER_ANALYZER_USER_TEMPLATE

MAX_PAPER_CHARS_FOR_PROMPT = 95_000


class EvidenceSnippet(BaseModel):
    """Verbatim or tightly grounded evidence snippet linked to a page number."""

    field: str
    page_number: int = Field(..., ge=1)
    snippet: str


class PaperAnalysis(BaseModel):
    """Pydantic-validated structured extraction for a single research paper."""

    paper_id: str
    filename: str
    title: str = "Not reported"
    authors: list[str] = Field(default_factory=lambda: ["Not reported"])
    publication_year: str = "Not reported"
    venue: str = "Not reported"
    research_objective: str = "Not reported"
    problem_statement: str = "Not reported"
    methodology: str = "Not reported"
    algorithms_and_techniques: list[str] = Field(default_factory=lambda: ["Not reported"])
    dataset: str = "Not reported"
    evaluation_metrics: list[str] = Field(default_factory=lambda: ["Not reported"])
    experimental_results: str = "Not reported"
    key_findings: list[str] = Field(default_factory=lambda: ["Not reported"])
    limitations: list[str] = Field(default_factory=lambda: ["Not reported"])
    future_research_scope: list[str] = Field(default_factory=lambda: ["Not reported"])
    references: list[str] = Field(default_factory=list)
    evidence_snippets: list[EvidenceSnippet] = Field(default_factory=list)
    is_relevant_to_theme: bool = True
    relevance_note: str = "Relevant to the project theme."

    @field_validator(
        "title",
        "publication_year",
        "venue",
        "research_objective",
        "problem_statement",
        "methodology",
        "dataset",
        "experimental_results",
        mode="before",
    )
    @classmethod
    def _default_not_reported(cls, value: object) -> str:
        if value is None:
            return "Not reported"
        text = str(value).strip()
        return text if text else "Not reported"

    @field_validator(
        "authors",
        "algorithms_and_techniques",
        "evaluation_metrics",
        "key_findings",
        "limitations",
        "future_research_scope",
        mode="before",
    )
    @classmethod
    def _default_list_not_reported(cls, value: object) -> list[str]:
        if not value:
            return ["Not reported"]
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else ["Not reported"]
        if isinstance(value, list):
            items = [str(v).strip() for v in value if v is not None and str(v).strip()]
            return items if items else ["Not reported"]
        return ["Not reported"]


def _prepare_paper_text_for_prompt(doc: PaperDocument) -> str:
    """Keep full page-marked text within prompt budget while preserving References."""
    text = doc.full_text or ""
    if len(text) <= MAX_PAPER_CHARS_FOR_PROMPT:
        return text

    # Keep the first 75k chars (title, abstract, intro, methods, results) and last 20k chars (conclusion/references)
    head = text[:75_000]
    tail = text[-20_000:]
    return (
        f"{head}\n\n"
        "[... MIDDLE SECTION TRUNCATED FOR LENGTH; REFERENCES & CONCLUSION FOLLOW ...]\n\n"
        f"{tail}"
    )


def _extract_raw_references_fallback(full_text: str) -> list[str]:
    """Deterministic fallback to capture numbered/bracketed references if LLM truncates them."""
    if not full_text:
        return []
    match = re.search(
        r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:references|bibliography)\s*(?:\n|$)",
        full_text,
        re.IGNORECASE,
    )
    if not match:
        return []
    ref_block = full_text[match.end() :]
    # Split on [1], [2] style or newline-separated entries
    bracket_entries = re.split(r"(?=\[\d+\]\s)", ref_block)
    cleaned: list[str] = []
    for entry in bracket_entries:
        compact = " ".join(line.strip() for line in entry.splitlines() if line.strip() and not line.strip().startswith("[Page "))
        if re.match(r"^\[\d+\]\s+\S+", compact) and len(compact) > 20:
            cleaned.append(compact)
    return cleaned[:100]


def analyze_paper(
    document: PaperDocument,
    project_theme: str,
    llm_client: GeminiClient,
) -> PaperAnalysis:
    """Run Agent 1 (Paper Analyzer) on a single extracted ``PaperDocument``."""
    if document.extraction_status != "ok":
        raise ValueError(
            f"Cannot analyze paper '{document.filename}' ({document.paper_id}) "
            f"with extraction_status='{document.extraction_status}'."
        )

    prompt = PAPER_ANALYZER_USER_TEMPLATE.format(
        project_theme=project_theme.strip(),
        paper_id=document.paper_id,
        filename=document.filename,
        pdf_title=document.pdf_title,
        pdf_author=document.pdf_author,
        page_count=document.page_count,
        paper_text=_prepare_paper_text_for_prompt(document),
    )

    analysis = llm_client.generate_structured(
        prompt=prompt,
        schema=PaperAnalysis,
        system_instruction=PAPER_ANALYZER_SYSTEM,
        temperature=0.1,
    )

    # Enforce authoritative paper_id, filename, and valid page bounds
    valid_evidence = [
        ev
        for ev in analysis.evidence_snippets
        if 1 <= ev.page_number <= max(1, document.page_count) and ev.snippet.strip()
    ]

    refs = [r.strip() for r in analysis.references if r and r.strip()]
    if not refs:
        refs = _extract_raw_references_fallback(document.full_text)

    dataset_val = analysis.dataset
    if dataset_val.lower() == "not reported":
        dataset_val = (
            "Not reported. The uploaded paper does not provide sufficient evidence "
            "to identify the dataset used."
        )

    return analysis.model_copy(
        update={
            "paper_id": document.paper_id,
            "filename": document.filename,
            "dataset": dataset_val,
            "evidence_snippets": valid_evidence,
            "references": refs,
        }
    )


def analyze_all_papers(
    documents: Sequence[PaperDocument],
    project_theme: str,
    llm_client: GeminiClient,
) -> list[PaperAnalysis]:
    """Analyze every readable paper in the uploaded collection sequentially."""
    analyses: list[PaperAnalysis] = []
    for doc in documents:
        if doc.extraction_status == "ok":
            analyses.append(analyze_paper(doc, project_theme=project_theme, llm_client=llm_client))
    return analyses
