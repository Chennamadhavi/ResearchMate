"""Agent 5: Literature Review Writer — produces the 12-section academic Markdown chapter."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Sequence

from agents.evidence_verifier import VerificationReport
from agents.gap_detector import GapDetectionOutput
from agents.paper_analyzer import PaperAnalysis
from agents.research_synthesizer import SynthesisOutput
from utils.citations import build_ieee_reference_list
from utils.llm_client import GeminiClient
from utils.prompts import (
    LITERATURE_WRITER_SYSTEM,
    LITERATURE_WRITER_USER_TEMPLATE,
)


def write_literature_review(
    papers: Sequence[PaperAnalysis],
    synthesis: SynthesisOutput,
    gaps: GapDetectionOutput,
    verification: VerificationReport,
    project_theme: str,
    llm_client: GeminiClient,
) -> tuple[str, dict[str, int], list[str]]:
    """Generate the final 12-section academic literature review in Markdown.

    Returns:
        ``(markdown_report, ieee_citation_map, ieee_references)``
    """
    if not papers:
        raise ValueError("Cannot generate a literature review without analyzed papers.")

    citation_map, ieee_references = build_ieee_reference_list(list(papers))
    ieee_mapping_lines = [
        f"- {p.paper_id} -> [{citation_map[p.paper_id]}] {ieee_references[idx]}"
        for idx, p in enumerate(papers)
    ]

    compact_papers = [p.model_dump(exclude={"references"}) for p in papers]
    prompt = LITERATURE_WRITER_USER_TEMPLATE.format(
        project_theme=project_theme.strip(),
        ieee_mapping_text="\n".join(ieee_mapping_lines),
        papers_json=json.dumps(compact_papers, indent=2),
        synthesis_json=synthesis.model_dump_json(indent=2),
        gaps_json=gaps.model_dump_json(indent=2),
        verification_json=verification.model_dump_json(indent=2),
    )

    markdown = llm_client.generate_text(
        prompt=prompt,
        system_instruction=LITERATURE_WRITER_SYSTEM,
        temperature=0.25,
    )

    # Ensure deterministic IEEE References block is appended if missing or incomplete
    if "## 12." not in markdown and "IEEE-Style References" not in markdown and "References" not in markdown:
        refs_block = "\n".join(f"- {ref}" for ref in ieee_references)
        markdown = f"{markdown.rstrip()}\n\n## 12. IEEE-Style References\n\n{refs_block}\n"

    return markdown, citation_map, ieee_references


def save_markdown_report(
    markdown_content: str,
    project_theme: str,
    output_dir: str = "outputs",
) -> str:
    """Save the generated Markdown literature review safely into ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", project_theme.strip().lower()).strip("_")
    slug = slug[:48] or "literature_review"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ResearchMate_{slug}_{timestamp}.md"
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(markdown_content)
    return filepath
