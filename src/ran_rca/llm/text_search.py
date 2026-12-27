# Author: Rajib Dash
"""Find causes in free text by its meaning instead of fixed phrases.

An embedding model turns each text into a list of numbers, so that texts with
a similar meaning get similar numbers. A ticket is compared with example
sentences, and the cause of the closest one is suggested. If no example is
close enough, or two causes are almost equally close, nothing is suggested.
"""
from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ran_rca.llm.client import EmbeddingClient, LLMError, load_llm_settings
from ran_rca.llm.text_examples import EXAMPLES, NO_FAULT
from ran_rca.reasoning.causes import CHECK_TO_CAUSE

logger = logging.getLogger(__name__)

_CHECKS = {cause[0]: name for name, cause in CHECK_TO_CAUSE.items()}
#: After a failure, wait this long before asking the server again.
RETRY_SECONDS = 60.0
#: Remember this many texts, because a live feed shows the same ones again.
CACHE_SIZE = 10_000

#: The model hardly notices a "not": "The fiber was not cut" is very close to
#: "The fiber was cut". So a text with a word from one of these groups only
#: matches an example that has one too.
_REVERSALS = (
    re.compile(r"\b(?:no|not|never|nobody|nothing|none|without|cannot)\b|n't\b", re.IGNORECASE),
    re.compile(r"\b(?:fine|good|ok|okay|normal|excellent|resolved|solved|repaired|fixed)\b", re.IGNORECASE),
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
#: Shorter sentences, such as "Hello team.", say too little.
_MIN_WORDS = 4


class Embedder(Protocol):
    """Anything that turns texts into vectors, such as ``EmbeddingClient``."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector for each text."""
        ...


@dataclass
class SearchLimits:
    """When a similar example is good enough. The values suit
    ``nomic-embed-text``; other models need their own. They are strict,
    because a wrong suggestion does more harm than a missing one."""

    #: Lowest similarity to the closest example, from -1 to 1.
    min_similarity: float = 0.75
    #: The closest cause must lead the second one by this much.
    min_lead: float = 0.02


def _unit(vector: Sequence[float]) -> list[float]:
    """Scale a vector to length 1, so that a product gives the similarity."""
    length = math.sqrt(sum(value * value for value in vector))
    if not length or not math.isfinite(length):
        raise LLMError("the model returned an unusable vector")
    return [value / length for value in vector]


class TextSearch:
    """Suggests the cause whose example sentences are closest to a text."""

    def __init__(
        self,
        embedder: Embedder,
        examples: Mapping[str, Sequence[str]] | None = None,
        limits: SearchLimits | None = None,
    ) -> None:
        """Create a search. ``examples`` are added to the built-in ones.
        Raises ``ValueError`` for an unknown cause code or an empty text."""
        self.embedder = embedder
        self.limits = limits or SearchLimits()
        self._examples = [(code, text) for code, texts in EXAMPLES.items() for text in texts]
        for code, texts in (examples or {}).items():
            if code != NO_FAULT and code not in _CHECKS:
                raise ValueError(f"unknown cause code {code!r}")
            if not texts or not all(text.strip() for text in texts):
                raise ValueError(f"empty example for {code}")
            self._examples += [(code, " ".join(text.split())) for text in texts]
        self._vectors: list[list[float]] = []
        self._found: dict[str, tuple[float, str, str] | None] = {}
        self._retry_at = 0.0

    def find(self, text: str) -> tuple[str, str] | None:
        """Return the check of the suggested cause and a note, or ``None``."""
        sentences = [" ".join(sentence.split()) for sentence in _SENTENCE_END.split(text)]
        long_enough = [sentence for sentence in sentences if len(sentence.split()) >= _MIN_WORDS]
        whole = " ".join(text.split())
        matches = [match for part in long_enough or [whole] if (match := self._match(part))]
        if not matches:
            return None
        _, check, note = max(matches)
        return check, note

    def _match(self, text: str) -> tuple[float, str, str] | None:
        """Return the similarity, check and note for one sentence."""
        if not text:
            return None
        if text in self._found:
            return self._found[text]
        if time.monotonic() < self._retry_at:
            return None
        try:
            if not self._vectors:
                self._vectors = self._embed([example for _, example in self._examples])
            vector = self._embed([text])[0]
        except LLMError as exc:
            self._retry_at = time.monotonic() + RETRY_SECONDS
            logger.warning("Searching text by phrases only: %s", exc)
            return None
        if len(self._found) >= CACHE_SIZE:
            self._found.clear()
        self._found[text] = self._closest(text, vector)
        return self._found[text]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector of length 1 for each text."""
        vectors = [_unit(vector) for vector in self.embedder.embed(texts)]
        sizes = {len(vector) for vector in [*vectors, *self._vectors[:1]]}
        if len(vectors) != len(texts) or len(sizes) != 1:
            raise LLMError("the model returned vectors that do not fit the texts")
        return vectors

    def _closest(self, text: str, vector: list[float]) -> tuple[float, str, str] | None:
        """Compare one sentence with every example."""
        best: dict[str, tuple[float, str]] = {}
        for (code, example), other in zip(self._examples, self._vectors, strict=True):
            similarity = sum(a * b for a, b in zip(vector, other, strict=True))
            if code not in best or similarity > best[code][0]:
                best[code] = (similarity, example)
        (code, (similarity, example)), (_, (second, _)) = sorted(
            best.items(), key=lambda item: item[1][0], reverse=True
        )[:2]
        limits = self.limits
        if code == NO_FAULT or similarity < limits.min_similarity or similarity - second < limits.min_lead:
            return None
        if any(group.search(text) and not group.search(example) for group in _REVERSALS):
            return None
        return similarity, _CHECKS[code], f'similar in meaning to "{example}" ({similarity:.2f})'


def load_text_search(path: str) -> TextSearch:
    """Read a YAML file such as ``configs/llm/text-search.yaml``. Raises
    ``ValueError`` if it is invalid."""
    import yaml

    settings = load_llm_settings(path)
    with open(path, encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    if unknown := set(data) - {"model", "limits", "examples"}:
        raise ValueError(f"unknown section: {', '.join(sorted(map(str, unknown)))}")
    limits, examples = data.get("limits") or {}, data.get("examples") or {}
    if not isinstance(limits, dict) or set(limits) - {"min_similarity", "min_lead"}:
        raise ValueError("'limits' may only contain min_similarity and min_lead")
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"'limits.{name}' must be a number from 0 to 1")
    if not isinstance(examples, dict) or not all(
        isinstance(texts, list) and all(isinstance(text, str) for text in texts)
        for texts in examples.values()
    ):
        raise ValueError("'examples' must contain a list of texts for each cause code")
    return TextSearch(EmbeddingClient(settings), examples, SearchLimits(**limits))
