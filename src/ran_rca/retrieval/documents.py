# Author: Rajib Dash
"""Knowledge documents and the small built-in sample set."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class KnowledgeDocument:
    """A single retrievable piece of domain knowledge."""

    doc_id: str
    title: str
    text: str
    tags: list[str] = field(default_factory=list)
    #: File the text came from; empty for built-in and settings entries.
    source: str = ""


def load_folder(folder: str, passage_chars: int = 1200) -> list[KnowledgeDocument]:
    """Read every ``.md`` and ``.txt`` file below a folder as passages.

    Files are split at blank lines into passages of about ``passage_chars``
    characters, so a search returns the relevant part of a long document.
    Raises ``ValueError`` if there is nothing to read.
    """
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"{folder} is not a folder")
    documents = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        passages = [""]
        for paragraph in filter(None, map(str.strip, re.split(r"\n\s*\n", text))):
            if passages[-1] and len(passages[-1]) + len(paragraph) > passage_chars:
                passages.append("")
            passages[-1] = f"{passages[-1]}\n\n{paragraph}".strip()
        source = path.relative_to(root).as_posix()
        for number, passage in enumerate(filter(None, passages), start=1):
            # The first line, usually a heading, serves as the title.
            title = passage.splitlines()[0].lstrip("# ")[:80]
            documents.append(KnowledgeDocument(f"{source}#{number}", title, passage, source=source))
    if not documents:
        raise ValueError(f"{folder} contains no .md or .txt text")
    return documents


def default_documents() -> list[KnowledgeDocument]:
    """A small built-in seed knowledge base covering common telecom RCA
    failure domains, written for this project (coverage/downtilt,
    mobility/handover, resource scheduling, interference, transport)."""
    return [
        KnowledgeDocument(
            doc_id="kb-downtilt",
            title="Serving cell downtilt and edge coverage loss",
            text=(
                "An excessive mechanical or digital downtilt angle reduces "
                "far-field coverage, lowering serving SS-RSRP/SINR at the "
                "cell edge and causing throughput degradation independent "
                "of mobility or scheduling."
            ),
            tags=["coverage", "downtilt", "engineering_parameter"],
        ),
        KnowledgeDocument(
            doc_id="kb-handover",
            title="Frequent handovers and mobility-driven degradation",
            text=(
                "A high handover count within a short trajectory window "
                "can introduce throughput interruptions during "
                "re-establishment, especially when combined with "
                "elevated UE speed."
            ),
            tags=["mobility", "handover"],
        ),
        KnowledgeDocument(
            doc_id="kb-rb-scheduling",
            title="Insufficient scheduled resource blocks",
            text=(
                "Average scheduled RBs below the nominal sufficiency "
                "threshold indicate resource scheduling constraints "
                "(e.g. congestion) that directly limit achievable "
                "downlink throughput."
            ),
            tags=["scheduling", "resource_blocks", "congestion"],
        ),
        KnowledgeDocument(
            doc_id="kb-interference",
            title="PCI collision and neighbor-cell interference",
            text=(
                "When a neighbor cell shares the same PCI-mod-N group as "
                "the serving cell, elevated interference can degrade "
                "SINR and reduce throughput even with strong RSRP."
            ),
            tags=["interference", "pci", "neighbor_cell"],
        ),
        KnowledgeDocument(
            doc_id="kb-overshoot",
            title="Serving cell overshoot and distant users",
            text=(
                "A cell that serves users beyond its intended range (over "
                "1 km in the paper's sample case) overshoots, so distant "
                "users stay on a cell that is not the best one for them."
            ),
            tags=["overshoot", "distance"],
        ),
        KnowledgeDocument(
            doc_id="kb-neighbor",
            title="Neighboring cell offers higher throughput",
            text=(
                "If a neighboring cell can provide higher throughput than "
                "the serving cell, the user may be attached to the wrong "
                "cell. This can look similar to downtilt and overlapping-"
                "coverage problems."
            ),
            tags=["neighbor_selection"],
        ),
        KnowledgeDocument(
            doc_id="kb-transport",
            title="Transport-layer bottlenecks affecting radio KPIs",
            text=(
                "A radio-layer KPI degradation can originate from a "
                "transport-network bottleneck (e.g. backhaul congestion) "
                "rather than the radio layer itself, requiring cross-"
                "layer correlation before attributing the cause."
            ),
            tags=["transport", "cross_layer"],
        ),
        KnowledgeDocument(
            doc_id="kb-sinr",
            title="Low SINR on the serving cell",
            text=(
                "A low signal-to-interference-plus-noise ratio forces robust, slow "
                "transmission formats. Check coverage, antenna tilt and interference "
                "from neighboring cells or external sources."
            ),
            tags=["sinr"],
        ),
        KnowledgeDocument(
            doc_id="kb-bler",
            title="High block error rate",
            text=(
                "Blocks that fail must be sent again, which uses up capacity. Check "
                "for low SINR, interference, fast movement and poor link adaptation."
            ),
            tags=["bler"],
        ),
        KnowledgeDocument(
            doc_id="kb-mimo",
            title="Low MIMO rank",
            text=(
                "With a rank near one, only a single data stream is sent at a time. "
                "Check for weak signal, a failed antenna branch, wrong cabling and "
                "the phone's capabilities."
            ),
            tags=["mimo"],
        ),
        KnowledgeDocument(
            doc_id="kb-vswr",
            title="High VSWR in the antenna line",
            text=(
                "A high voltage standing wave ratio means that transmit power is "
                "reflected before it reaches the antenna. Check connectors, feeders, "
                "jumpers and the antenna for damage or water."
            ),
            tags=["vswr"],
        ),
        KnowledgeDocument(
            doc_id="kb-rlf",
            title="Repeated radio link failures",
            text=(
                "After a radio link failure the phone must connect again, which "
                "interrupts data. Check coverage holes, interference, late handovers "
                "and missing neighbor relations."
            ),
            tags=["radio_link_failure"],
        ),
    ]
