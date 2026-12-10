"""Directed citation relationship graph using NetworkX and PyVis."""

from __future__ import annotations

import os
import re
from typing import Sequence

import networkx as nx
from pydantic import BaseModel, Field
from pyvis.network import Network

from agents.paper_analyzer import PaperAnalysis


class CitationEdge(BaseModel):
    """Verified directed citation edge from citing paper to cited paper."""

    citing_paper_id: str
    cited_paper_id: str
    matched_reference: str
    confidence: str = "High"


class UnverifiedCitationCandidate(BaseModel):
    """Uncertain reference match recorded transparently without adding a graph edge."""

    citing_paper_id: str
    candidate_cited_paper_id: str
    matched_reference: str
    reason: str
    status: str = "Unverified"


class CitationGraphResult(BaseModel):
    """Summary and outputs of citation network analysis."""

    node_count: int = 0
    edge_count: int = 0
    edges: list[CitationEdge] = Field(default_factory=list)
    unverified_candidates: list[UnverifiedCitationCandidate] = Field(default_factory=list)
    highly_referenced_papers: list[str] = Field(default_factory=list)
    in_degrees: dict[str, int] = Field(default_factory=dict)
    html_content: str = ""
    html_path: str = ""


_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "and",
    "in",
    "on",
    "to",
    "with",
    "using",
    "based",
    "via",
    "by",
    "from",
    "study",
    "analysis",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def _significant_tokens(text: str) -> set[str]:
    tokens = _normalize_text(text).split()
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def _extract_surnames(authors: Sequence[str]) -> set[str]:
    surnames: set[str] = set()
    for author in authors:
        cleaned = author.strip()
        if not cleaned or cleaned.lower() == "not reported":
            continue
        if "," in cleaned:
            surname = cleaned.split(",", 1)[0].strip().lower()
        else:
            parts = cleaned.split()
            surname = parts[-1].strip().lower() if parts else ""
        surname = re.sub(r"[^a-z]", "", surname)
        if len(surname) >= 3:
            surnames.add(surname)
    return surnames


def build_citation_graph(
    papers: Sequence[PaperAnalysis],
    output_html_path: str | None = None,
) -> tuple[nx.DiGraph, CitationGraphResult]:
    """Construct a NetworkX DiGraph and PyVis HTML visualization from verified matches.

    Only creates a directed edge when title/author/year evidence strongly matches
    another uploaded paper. Uncertain matches are stored as ``unverified_candidates``
    and never drawn as edges.
    """
    graph = nx.DiGraph()
    for paper in papers:
        graph.add_node(
            paper.paper_id,
            title=paper.title,
            year=paper.publication_year,
            filename=paper.filename,
        )

    edges: list[CitationEdge] = []
    unverified: list[UnverifiedCitationCandidate] = []
    seen_pairs: set[tuple[str, str]] = set()

    for citing in papers:
        for raw_ref in citing.references:
            norm_ref = _normalize_text(raw_ref)
            ref_tokens = _significant_tokens(raw_ref)
            if not norm_ref:
                continue

            for target in papers:
                if target.paper_id == citing.paper_id:
                    continue
                if target.title.lower() == "not reported" or len(target.title.strip()) < 10:
                    continue

                norm_title = _normalize_text(target.title)
                title_tokens = _significant_tokens(target.title)
                if not title_tokens:
                    continue

                # Compute overlap ratio of title tokens appearing in the reference string
                overlap = len(title_tokens & ref_tokens) / len(title_tokens)
                substring_match = len(norm_title) >= 20 and norm_title in norm_ref

                year_ok = True
                if (
                    target.publication_year.isdigit()
                    and re.search(r"\b(19|20)\d{2}\b", raw_ref)
                ):
                    ref_years = set(re.findall(r"\b(?:19|20)\d{2}\b", raw_ref))
                    year_ok = target.publication_year in ref_years

                surnames = _extract_surnames(target.authors)
                author_hit = any(s in norm_ref for s in surnames) if surnames else True

                pair = (citing.paper_id, target.paper_id)
                if (substring_match or overlap >= 0.80) and year_ok and (author_hit or overlap >= 0.90):
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        graph.add_edge(
                            citing.paper_id,
                            target.paper_id,
                            reference=raw_ref,
                        )
                        edges.append(
                            CitationEdge(
                                citing_paper_id=citing.paper_id,
                                cited_paper_id=target.paper_id,
                                matched_reference=raw_ref[:240],
                                confidence="High",
                            )
                        )
                elif overlap >= 0.45 or (surnames and any(s in norm_ref for s in surnames) and year_ok and overlap >= 0.25):
                    unverified.append(
                        UnverifiedCitationCandidate(
                            citing_paper_id=citing.paper_id,
                            candidate_cited_paper_id=target.paper_id,
                            matched_reference=raw_ref[:240],
                            reason=(
                                f"Partial overlap ({overlap:.0%}) with {target.paper_id} "
                                "is insufficient for a verified citation edge."
                            ),
                            status="Unverified",
                        )
                    )

    in_degrees = {pid: int(graph.in_degree(pid)) for pid in graph.nodes()}
    max_in = max(in_degrees.values(), default=0)
    highly_referenced = (
        [pid for pid, deg in in_degrees.items() if deg == max_in and deg > 0]
        if max_in > 0
        else []
    )

    html_content = _render_pyvis_html(
        papers=papers,
        edges=edges,
        in_degrees=in_degrees,
        highly_referenced=set(highly_referenced),
        output_html_path=output_html_path,
    )

    result = CitationGraphResult(
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        edges=edges,
        unverified_candidates=unverified,
        highly_referenced_papers=highly_referenced,
        in_degrees=in_degrees,
        html_content=html_content,
        html_path=output_html_path or "",
    )
    return graph, result


def _render_pyvis_html(
    papers: Sequence[PaperAnalysis],
    edges: Sequence[CitationEdge],
    in_degrees: dict[str, int],
    highly_referenced: set[str],
    output_html_path: str | None = None,
) -> str:
    """Render an interactive PyVis HTML network for Streamlit embedding."""
    net = Network(
        height="480px",
        width="100%",
        directed=True,
        bgcolor="#0f172a",
        font_color="#f8fafc",
    )
    net.barnes_hut(gravity=-2200, central_gravity=0.35, spring_length=160)

    for paper in papers:
        in_deg = in_degrees.get(paper.paper_id, 0)
        is_top = paper.paper_id in highly_referenced
        short_title = (
            paper.title[:48] + "..." if len(paper.title) > 48 else paper.title
        )
        year_label = (
            paper.publication_year
            if paper.publication_year.lower() != "not reported"
            else "Year N/A"
        )
        label = f"{paper.paper_id} ({year_label})\n{short_title}"
        tooltip = (
            f"<b>{paper.paper_id}: {paper.title}</b><br>"
            f"Year: {paper.publication_year}<br>"
            f"In-collection citations received: {in_deg}"
        )
        net.add_node(
            paper.paper_id,
            label=label,
            title=tooltip,
            color="#f59e0b" if is_top else "#38bdf8",
            size=28 + (in_deg * 8),
            shape="dot",
            borderWidth=3 if is_top else 1,
        )

    for edge in edges:
        net.add_edge(
            edge.citing_paper_id,
            edge.cited_paper_id,
            title=edge.matched_reference,
            arrows="to",
            color="#94a3b8",
        )

    html = net.generate_html(notebook=False)
    if output_html_path:
        os.makedirs(os.path.dirname(output_html_path) or ".", exist_ok=True)
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write(html)
    return html
