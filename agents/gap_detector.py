"""Agent 3: Research Gap Detector — evidence-backed gap discovery within the collection."""

from __future__ import annotations

import json
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from agents.paper_analyzer import PaperAnalysis
from agents.research_synthesizer import SynthesisOutput
from utils.llm_client import GeminiClient
from utils.prompts import GAP_DETECTOR_SYSTEM, GAP_DETECTOR_USER_TEMPLATE

GapCategory = Literal[
    "Explicitly reported limitation",
    "Cross-paper observation",
    "Inferred potential research opportunity",
]

EvidenceStrength = Literal["High", "Medium", "Low"]


class GapEvidence(BaseModel):
    """Paper and page-level support for a detected research gap."""

    paper_id: str
    page_number: int | None = None
    snippet: str


class ResearchGap(BaseModel):
    """Single identified limitation or potential research gap."""

    gap_id: str
    title: str
    category: GapCategory
    gap_description: str
    supporting_papers: list[str] = Field(default_factory=list)
    supporting_evidence: list[GapEvidence] = Field(default_factory=list)
    why_it_matters: str
    possible_research_direction: str
    evidence_strength: EvidenceStrength = "Medium"


class GapDetectionOutput(BaseModel):
    """Structured output produced by Agent 3 (Research Gap Detector)."""

    collection_scope_disclaimer: str = (
        "All gaps below represent potential research gaps within the reviewed "
        "collection of uploaded papers, not universal claims about all literature."
    )
    repeated_limitations: list[str] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)


def _qualify_universal_claims(text: str) -> str:
    """Soften overbroad universal novelty wording if generated."""
    replacements = [
        ("no prior work has", "within the reviewed collection, none of the papers"),
        ("never been explored", "not explored within the reviewed collection"),
        ("completely unexplored in literature", "unaddressed within the reviewed collection"),
        ("universally missing", "missing across the reviewed collection"),
    ]
    updated = text
    for bad, safe in replacements:
        if bad in updated.lower():
            # Case-insensitive safe replacement
            import re

            updated = re.sub(re.escape(bad), safe, updated, flags=re.IGNORECASE)
    return updated


def detect_research_gaps(
    papers: Sequence[PaperAnalysis],
    synthesis: SynthesisOutput,
    project_theme: str,
    llm_client: GeminiClient,
) -> GapDetectionOutput:
    """Run Agent 3 (Research Gap Detector) over analyzed papers and synthesis."""
    if not papers:
        raise ValueError("Cannot detect research gaps with zero analyzed papers.")

    compact_papers = [p.model_dump(exclude={"references"}) for p in papers]
    prompt = GAP_DETECTOR_USER_TEMPLATE.format(
        project_theme=project_theme.strip(),
        papers_json=json.dumps(compact_papers, indent=2),
        synthesis_json=synthesis.model_dump_json(indent=2),
    )

    result = llm_client.generate_structured(
        prompt=prompt,
        schema=GapDetectionOutput,
        system_instruction=GAP_DETECTOR_SYSTEM,
        temperature=0.2,
    )

    sanitized_gaps: list[ResearchGap] = []
    valid_ids = {p.paper_id for p in papers}
    for idx, gap in enumerate(result.gaps, start=1):
        filtered_papers = [pid for pid in gap.supporting_papers if pid in valid_ids]
        if not filtered_papers and gap.supporting_evidence:
            filtered_papers = sorted(
                {ev.paper_id for ev in gap.supporting_evidence if ev.paper_id in valid_ids}
            )
        sanitized_gaps.append(
            gap.model_copy(
                update={
                    "gap_id": gap.gap_id or f"G{idx}",
                    "gap_description": _qualify_universal_claims(gap.gap_description),
                    "supporting_papers": filtered_papers,
                }
            )
        )

    return result.model_copy(
        update={
            "collection_scope_disclaimer": (
                "All findings reflect potential limitations and research opportunities "
                f"observed within this reviewed collection of {len(papers)} paper(s) and do not claim "
                "universal novelty across all published literature."
            ),
            "gaps": sanitized_gaps,
        }
    )
