"""Reference-document loading and keyword retrieval (the grounding layer).

The document is loaded once at startup and split into sections by Markdown
headings. Retrieval is a transparent term-overlap score normalized by section
length, with a bonus for query terms that appear in a section title. No
embeddings, no vector store.

The retriever interface (:meth:`KnowledgeBase.retrieve` /
:meth:`KnowledgeBase.context_block`) is deliberately small so it could later be
swapped for an embedding index without touching callers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .config import get_settings

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_WORD_RE = re.compile(r"[a-z0-9]+")

# A small stopword set — enough to stop common words from dominating overlap.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "have", "how", "i", "if", "in", "is", "it", "me", "my", "of",
    "on", "or", "should", "so", "that", "the", "this", "to", "was", "what",
    "when", "where", "which", "will", "with", "you", "your",
}

_TITLE_BONUS = 1.5


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Section:
    """One titled chunk of the reference document."""

    title: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}".strip()


def _read_document(path: Path) -> str:
    """Read the raw text of a .md/.txt file, or a .pdf via lazy pypdf."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader  # lazy import: only when a PDF is used

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8")


def _split_sections(raw: str) -> list[Section]:
    """Split raw markdown into sections by heading lines.

    Text before the first heading (if any) is kept under an "Introduction"
    title so nothing is lost.
    """
    sections: list[Section] = []
    current_title = "Introduction"
    current_body: list[str] = []

    def flush() -> None:
        body = "\n".join(current_body).strip()
        if current_title.strip() or body:
            sections.append(Section(title=current_title.strip(), body=body))

    for line in raw.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            current_title = match.group(2)
            current_body = []
        else:
            current_body.append(line)
    flush()

    # Drop a leading empty Introduction with no body (clean docs start with #).
    if sections and sections[0].title == "Introduction" and not sections[0].body:
        sections.pop(0)
    return sections


class KnowledgeBase:
    """A loaded reference document with keyword retrieval over its sections."""

    def __init__(self, doc_name: str, sections: list[Section]) -> None:
        self.doc_name = doc_name
        self.sections = sections

    @classmethod
    def from_path(cls, path: Path) -> "KnowledgeBase":
        raw = _read_document(path)
        return cls(doc_name=path.stem, sections=_split_sections(raw))

    def _score(self, query_terms: list[str], section: Section) -> float:
        if not query_terms:
            return 0.0
        body_terms = _tokenize(section.text)
        if not body_terms:
            return 0.0
        body_set = set(body_terms)
        title_set = set(_tokenize(section.title))
        overlap = sum(1 for t in query_terms if t in body_set)
        if overlap == 0:
            return 0.0
        title_hits = sum(1 for t in query_terms if t in title_set)
        score = overlap / math.sqrt(len(body_terms))
        score += _TITLE_BONUS * title_hits
        return score

    def retrieve(self, query: str, k: int = 4) -> list[Section]:
        """Return the top ``k`` sections for ``query``.

        Falls back to the first ``k`` sections when nothing matches, so the
        model can still answer faithfully from the doc rather than guess.
        """
        if not self.sections:
            return []
        query_terms = _tokenize(query)
        scored = [(self._score(query_terms, s), i, s) for i, s in enumerate(self.sections)]
        matched = [t for t in scored if t[0] > 0]
        if not matched:
            return self.sections[:k]
        # Sort by score desc, then original order for stable ties.
        matched.sort(key=lambda t: (-t[0], t[1]))
        return [s for _, _, s in matched[:k]]

    def context_block(self, query: str, k: int = 4) -> str:
        """Format the top ``k`` sections as ``## title\\nbody`` blocks."""
        parts = [f"## {s.title}\n{s.body}".strip() for s in self.retrieve(query, k)]
        return "\n\n".join(parts)

    def source_labels(self, query: str, k: int = 4) -> list[str]:
        """Return ``"<docname> - <section title>"`` for each retrieved section."""
        return [f"{self.doc_name} - {s.title}" for s in self.retrieve(query, k)]


_kb: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """Load (and cache) the configured reference document."""
    global _kb
    if _kb is None:
        _kb = KnowledgeBase.from_path(get_settings().protocol_path)
    return _kb


def reset_knowledge_base() -> None:
    """Clear the cached knowledge base (used by tests)."""
    global _kb
    _kb = None
