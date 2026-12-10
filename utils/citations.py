"""IEEE-style citation formatting and reference numbering utilities."""

from __future__ import annotations

import re
from typing import Any


def _format_single_author_ieee(name: str) -> str:
    """Convert an author name like 'John Michael Doe' into 'J. M. Doe' when possible."""
    cleaned = " ".join(name.strip().split())
    if not cleaned or cleaned.lower() == "not reported":
        return ""
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",", 1)]
        last = parts[0]
        given_tokens = [t for t in parts[1].split() if t]
        initials = " ".join(f"{t[0].upper()}." for t in given_tokens)
        return f"{initials} {last}".strip()

    tokens = cleaned.split()
    if len(tokens) == 1:
        return tokens[0]
    initials = " ".join(
        t if (len(t) <= 2 and t.endswith(".")) else f"{t[0].upper()}."
        for t in tokens[:-1]
    )
    return f"{initials} {tokens[-1]}".strip()


def format_authors_ieee(authors: list[str] | str) -> str:
    """Format a list of author names in IEEE style without inventing missing authors."""
    if isinstance(authors, str):
        if not authors.strip() or authors.strip().lower() == "not reported":
            return "Authors Not Reported"
        author_list = [a.strip() for a in re.split(r";|,(?=\s*[A-Z])|\band\b", authors) if a.strip()]
    else:
        author_list = [a.strip() for a in authors if a and a.strip() and a.strip().lower() != "not reported"]

    if not author_list:
        return "Authors Not Reported"

    formatted = [_format_single_author_ieee(a) for a in author_list]
    formatted = [f for f in formatted if f]
    if not formatted:
        return "Authors Not Reported"

    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    if len(formatted) > 6:
        return f"{formatted[0]} et al."
    return ", ".join(formatted[:-1]) + f", and {formatted[-1]}"


def format_ieee_reference(paper: Any, citation_number: int) -> str:
    """Build a verifiable IEEE-style reference string from a PaperAnalysis object or dict."""
    if hasattr(paper, "model_dump"):
        data = paper.model_dump()
    elif isinstance(paper, dict):
        data = paper
    else:
        raise TypeError(f"Unsupported paper object type: {type(paper)}")

    authors_str = format_authors_ieee(data.get("authors", []))
    title = (data.get("title") or "").strip() or "Title Not Reported"
    if title.lower() == "not reported":
        title = f"Untitled Document ({data.get('filename', 'Unknown file')})"

    venue = (data.get("venue") or "").strip()
    year = (data.get("publication_year") or "").strip()

    parts = [f"[{citation_number}] {authors_str}, \"{title},\""]
    if venue and venue.lower() != "not reported":
        parts.append(f"*{venue}*,")
    else:
        parts.append("Publication Venue Not Reported,")

    if year and year.lower() != "not reported":
        parts.append(f"{year}.")
    else:
        parts.append("Year Not Reported.")

    return " ".join(parts)


def build_ieee_reference_list(papers: list[Any]) -> tuple[dict[str, int], list[str]]:
    """Assign sequential IEEE numbers [1..N] to papers and return (id->num, references)."""
    citation_map: dict[str, int] = {}
    references: list[str] = []

    for idx, paper in enumerate(papers, start=1):
        paper_id = (
            paper.paper_id if hasattr(paper, "paper_id") else paper.get("paper_id", f"P{idx}")
        )
        citation_map[paper_id] = idx
        references.append(format_ieee_reference(paper, idx))

    return citation_map, references
