# Author: Rajib Dash
"""Retrieval / query stubs for structured telecom knowledge.

Implements a lightweight stand-in for the "Structured Knowledge
Representation" and retrieval-augmented-generation (RAG) ideas described
in Sections 3.2 and 7.3 of docs/paper/AI-ML-or-LLM-RCA.md. In a production system
this would query a vector database / knowledge graph of 3GPP specs,
vendor manuals, and historical incidents; here it provides a small,
dependency-free in-memory store with keyword and tag lookup, so the rest
of the pipeline has a concrete interface to build against.
"""
from __future__ import annotations

from typing import Dict, List

from ran_rca.retrieval.documents import KnowledgeDocument, default_documents


class KnowledgeBase:
    """A minimal in-memory knowledge base with keyword-based retrieval.

    This stands in for retrieval over 3GPP specifications, vendor
    manuals, troubleshooting rules, and historical incident reports as
    described in the paper's discussion of RAG-based knowledge grounding.
    """

    def __init__(self, documents: List[KnowledgeDocument] | None = None) -> None:
        """Load the given documents, or the built-in samples if none are given."""
        self._documents: Dict[str, KnowledgeDocument] = {}
        for doc in documents or default_documents():
            self.add(doc)

    def add(self, document: KnowledgeDocument) -> None:
        """Add a document, replacing any existing one with the same ``doc_id``."""
        self._documents[document.doc_id] = document

    def all(self) -> List[KnowledgeDocument]:
        """Return every document, in the order added."""
        return list(self._documents.values())

    def search(self, query: str, top_k: int = 3) -> List[KnowledgeDocument]:
        """Return up to ``top_k`` documents ranked by naive keyword overlap
        with ``query`` (case-insensitive substring/token matching)."""
        query_tokens = {tok for tok in query.lower().split() if tok}
        scored = []
        for doc in self._documents.values():
            haystack = f"{doc.title} {doc.text} {' '.join(doc.tags)}".lower()
            score = sum(1 for tok in query_tokens if tok in haystack)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def search_by_tag(self, tag: str) -> List[KnowledgeDocument]:
        """Return every document that carries exactly this tag."""
        return [doc for doc in self._documents.values() if tag in doc.tags]
