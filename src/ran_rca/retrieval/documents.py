# Author: Rajib Dash
"""Knowledge documents and the small built-in sample set."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ran_rca.retrieval.entries import ENTRIES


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
        KnowledgeDocument(
            doc_id="kb-coverage",
            title="Weak coverage",
            text=(
                "The user receives the serving cell weakly. Check for coverage holes, "
                "indoor loss, blocked paths, antenna tilt and direction, and low "
                "transmit power."
            ),
            tags=["weak_coverage"],
        ),
        KnowledgeDocument(
            doc_id="kb-load",
            title="Overloaded cell",
            text=(
                "Nearly all resource blocks are in use, so each user gets fewer. "
                "Consider load balancing, more carriers or more capacity."
            ),
            tags=["cell_load"],
        ),
        KnowledgeDocument(
            doc_id="kb-pdcch",
            title="Control channel shortage",
            text=(
                "Users can only be scheduled if there is room on the control channel. "
                "Check the number of users and the control channel configuration."
            ),
            tags=["control_channel"],
        ),
        KnowledgeDocument(
            doc_id="kb-uplink-interference",
            title="High uplink interference",
            text=(
                "Possible sources are neighboring cells, lost synchronization, "
                "atmospheric ducting, passive intermodulation and illegal "
                "transmitters. Compare times, directions and neighboring sites."
            ),
            tags=["uplink_interference"],
        ),
        KnowledgeDocument(
            doc_id="kb-sync",
            title="Lost time synchronization",
            text=(
                "TDD cells must send and receive at the same time. A cell that has "
                "lost its clock disturbs its neighbors. Check the GPS antenna and "
                "the timing source."
            ),
            tags=["synchronization"],
        ),
        KnowledgeDocument(
            doc_id="kb-handover-failure",
            title="Failed handovers",
            text=(
                "Handovers can be triggered too late, too early or toward the wrong "
                "cell. Check the handover settings, coverage overlap and neighbor "
                "relations."
            ),
            tags=["handover_failure"],
        ),
        KnowledgeDocument(
            doc_id="kb-neighbor-relation",
            title="Missing neighbor relations",
            text=(
                "A phone cannot be handed over to a cell that is not defined as a "
                "neighbor. Compare the cells that phones report with the neighbor list."
            ),
            tags=["neighbor_relation"],
        ),
        KnowledgeDocument(
            doc_id="kb-link-adaptation",
            title="Low modulation despite a good signal",
            text=(
                "Check channel quality reports, link adaptation settings, the "
                "highest modulation allowed and the phone's capabilities."
            ),
            tags=["link_adaptation"],
        ),
        KnowledgeDocument(
            doc_id="kb-carriers",
            title="Missing carriers",
            text=(
                "Carrier aggregation or dual connectivity is not used as planned. "
                "Check secondary cell coverage, thresholds, licenses and phone support."
            ),
            tags=["carrier_aggregation"],
        ),
        KnowledgeDocument(
            doc_id="kb-branch",
            title="Unequal antenna branches",
            text=(
                "A large difference between receive branches suggests a broken "
                "branch, feeder or connector, or swapped cables."
            ),
            tags=["antenna_branch"],
        ),
        KnowledgeDocument(
            doc_id="kb-sleeping-cell",
            title="Traffic has almost stopped",
            text=(
                "A cell can look healthy without serving anyone. Check whether phones "
                "can access it, then consider a restart. Rule out normal quiet hours."
            ),
            tags=["sleeping_cell"],
        ),
        KnowledgeDocument(
            doc_id="kb-energy-saving",
            title="Energy saving is active",
            text=(
                "Energy saving can switch off carriers or antenna branches. Check "
                "whether it ends in time when traffic rises."
            ),
            tags=["energy_saving"],
        ),
        KnowledgeDocument(
            doc_id="kb-plan",
            title="Settings differ from the plan",
            text=(
                "A setting was changed or never applied. Check the change history, "
                "and whether the plan or the network is right."
            ),
            tags=["network_plan"],
        ),
        KnowledgeDocument(
            doc_id="kb-backhaul",
            title="Backhaul congestion or packet loss",
            text=(
                "Data is delayed or lost between the site and the core network. Check "
                "link capacity, traffic shaping and the quality of microwave links."
            ),
            tags=["backhaul"],
        ),
        *(
            KnowledgeDocument(f"kb-{tag.replace('_', '-')}", title, text, [tag])
            for tag, title, text in ENTRIES
        ),
    ]
