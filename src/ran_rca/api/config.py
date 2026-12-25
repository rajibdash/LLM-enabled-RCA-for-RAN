# Author: Rajib Dash
"""Load pipeline settings from a YAML file.

See ``configs/pipeline.yaml`` for every available setting. Settings that
are left out keep their defaults, and unknown names are rejected so that a
typing mistake is not silently ignored.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import timedelta
from typing import Any

from ran_rca.correlation.correlator import DEFAULT_TIME_WINDOW
from ran_rca.llm.engine import LLMReasoningEngine, Model
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.reasoning.text_hints import compile_phrases
from ran_rca.retrieval.documents import KnowledgeDocument, load_folder
from ran_rca.retrieval.retriever import KnowledgeBase
from ran_rca.validation.validator import ScoringSettings


@dataclass
class PipelineConfig:
    """Everything about the pipeline that can be tuned without code."""

    thresholds: DiagnosticThresholds = field(default_factory=DiagnosticThresholds)
    scoring: ScoringSettings = field(default_factory=ScoringSettings)
    time_window: timedelta = DEFAULT_TIME_WINDOW
    ordered: bool = False
    knowledge: list[KnowledgeDocument] = field(default_factory=list)
    #: Extra phrases to look for in text, for each cause code.
    text_phrases: dict[str, list[str]] = field(default_factory=dict)

    def build_engine(
        self, knowledge_folder: str | None = None, model: Model | None = None
    ) -> ReasoningEngine:
        """Create an engine with these settings.

        Extra knowledge is added to the built-in documents, or replaces those
        with the same ID. ``knowledge_folder`` adds the text files of a
        folder, and ``model`` adds a language model's opinion.
        """
        knowledge_base = KnowledgeBase()
        for document in self.knowledge:
            knowledge_base.add(document)
        for document in load_folder(knowledge_folder) if knowledge_folder else []:
            knowledge_base.add(document)
        if model is not None:
            return LLMReasoningEngine(model, knowledge_base, self.thresholds, self.ordered, self.text_phrases)
        return ReasoningEngine(knowledge_base, self.thresholds, self.ordered, self.text_phrases)


def _numbers(cls: type, section: str, values: Any) -> Any:
    """Create ``cls`` from a mapping of non-negative numbers. Only limits in
    dB or dBm may be negative."""
    if not isinstance(values, dict):
        raise ValueError(f"'{section}' must contain name: value pairs")
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"unknown setting in '{section}': {', '.join(sorted(map(str, unknown)))}")
    for name, value in values.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not number or not (value >= 0 or str(name).endswith(("_db", "_dbm"))):
            raise ValueError(f"'{section}.{name}' must be a number of 0 or more")
    return cls(**values)


def _documents(values: Any) -> list[KnowledgeDocument]:
    """Create knowledge documents from a list of mappings."""
    if not isinstance(values, list):
        raise ValueError("'knowledge' must be a list")
    documents = []
    for value in values:
        try:
            document = KnowledgeDocument(**value)
        except TypeError as exc:
            raise ValueError(f"invalid entry in 'knowledge': {exc}") from exc
        if not isinstance(document.tags, list):
            raise ValueError("'tags' in 'knowledge' must be a list")
        documents.append(document)
    return documents


def _phrases(values: Any) -> dict[str, list[str]]:
    """Check the extra text phrases: a list of texts for each cause code."""
    if not isinstance(values, dict) or not all(
        isinstance(items, list) and all(isinstance(item, str) for item in items)
        for items in values.values()
    ):
        raise ValueError("'text_phrases' must contain a list of texts for each cause code")
    try:
        compile_phrases(values)
    except ValueError as exc:
        raise ValueError(f"'text_phrases': {exc}") from exc
    return values


def load_config(path: str) -> PipelineConfig:
    """Read a YAML settings file. Raises ``ValueError`` if it is invalid."""
    # Imported here so that the pipeline runs without PyYAML when no settings
    # file is used, for example from a plain checkout.
    import yaml

    with open(path, encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("the settings file must contain name: value pairs")

    known = {"thresholds", "scoring", "time_window_minutes", "ordered", "knowledge", "text_phrases"}
    if unknown := set(data) - known:
        raise ValueError(f"unknown setting: {', '.join(sorted(map(str, unknown)))}")

    minutes = data.get("time_window_minutes", DEFAULT_TIME_WINDOW.total_seconds() / 60)
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not minutes >= 0:
        raise ValueError("'time_window_minutes' must be a number of 0 or more")
    ordered = data.get("ordered", False)
    if not isinstance(ordered, bool):
        raise ValueError("'ordered' must be true or false")

    return PipelineConfig(
        thresholds=_numbers(DiagnosticThresholds, "thresholds", data.get("thresholds") or {}),
        scoring=_numbers(ScoringSettings, "scoring", data.get("scoring") or {}),
        time_window=timedelta(minutes=minutes),
        ordered=ordered,
        knowledge=_documents(data.get("knowledge") or []),
        text_phrases=_phrases(data.get("text_phrases") or {}),
    )
