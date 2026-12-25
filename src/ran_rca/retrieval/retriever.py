# Author: Rajib Dash
"""Search over structured telecom knowledge.

Implements a lightweight stand-in for the "Structured Knowledge
Representation" and retrieval-augmented-generation (RAG) ideas described
in Sections 3.2 and 7.3 of docs/paper/AI-ML-or-LLM-RCA.md. In a production system
this would query a vector database / knowledge graph of 3GPP specs,
vendor manuals, and historical incidents; here it is a small, dependency-free
in-memory store with keyword search and tag lookup. Text files such as site
guides or incident reports can be added with ``documents.load_folder``.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from ran_rca.retrieval.documents import KnowledgeDocument, default_documents

#: Words too common to say anything about the topic.
_STOP_WORDS = frozenset("a an and are as at by for from in is it of on or that the this to with".split())


def _words(text: str) -> list[str]:
    """Split text into lower-case words, treating plurals like singulars."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
        if w not in _STOP_WORDS
    ]


class KnowledgeBase:
    """A minimal in-memory knowledge base with keyword-based retrieval.

    This stands in for retrieval over 3GPP specifications, vendor
    manuals, troubleshooting rules, and historical incident reports as
    described in the paper's discussion of RAG-based knowledge grounding.
    """

    def __init__(self, documents: list[KnowledgeDocument] | None = None) -> None:
        """Load the given documents, or the built-in samples if none are given."""
        self._documents: dict[str, KnowledgeDocument] = {}
        for doc in default_documents() if documents is None else documents:
            self.add(doc)

    def add(self, document: KnowledgeDocument) -> None:
        """Add a document, replacing any existing one with the same ``doc_id``."""
        self._documents[document.doc_id] = document

    def all(self) -> list[KnowledgeDocument]:
        """Return every document, in the order added."""
        return list(self._documents.values())

    def search(self, query: str, top_k: int = 3) -> list[KnowledgeDocument]:
        """Return up to ``top_k`` documents that best match the query words."""
        return self._rank(query, self.all(), top_k)

    def search_files(self, query: str, top_k: int = 2) -> list[KnowledgeDocument]:
        """Like ``search``, but only in documents loaded from files."""
        return self._rank(query, [doc for doc in self.all() if doc.source], top_k)

    @staticmethod
    def _rank(query: str, documents: list[KnowledgeDocument], top_k: int) -> list[KnowledgeDocument]:
        """Rank documents with BM25, a standard keyword-search formula.

        Rare words count more than common ones, and long documents get no
        advantage from their length.
        """
        words = [Counter(_words(f"{d.title} {d.text} {' '.join(d.tags)}")) for d in documents]
        if not words:
            return []
        average = sum(count.total() for count in words) / len(words) or 1.0
        scores = [0.0] * len(documents)
        for word in set(_words(query)):
            containing = sum(word in count for count in words)
            rarity = math.log(1 + (len(words) - containing + 0.5) / (containing + 0.5))
            for index, count in enumerate(words):
                # 1.5 and 0.75 are the usual BM25 constants.
                length = 1.5 * (0.25 + 0.75 * count.total() / average)
                scores[index] += rarity * count[word] * 2.5 / (count[word] + length)
        order = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
        return [documents[i] for i in order[:top_k] if scores[i] > 0]

    def search_by_tag(self, tag: str) -> list[KnowledgeDocument]:
        """Return every document that carries exactly this tag."""
        return [doc for doc in self._documents.values() if tag in doc.tags]
