# Author: Rajib Dash
"""Prompt templates and prompt builders for LLM-enabled RCA.

Implements the canonical-context-structuring idea from Section 4.1 of
docs/paper/AI-ML-or-LLM-RCA.md: evidence is rendered into fixed semantic slots
(Bottleneck Snapshot, UE Global State, Trajectory-Level Events,
Engineering Parameters) so that an LLM (or a human reviewer) always sees
a stable, comparable context regardless of the underlying raw telemetry
format.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from ran_rca.common.models import Evidence, EvidenceGroup, RootCauseHypothesis
from ran_rca.reasoning.causes import CHECK_TO_CAUSE

#: Instructions placed at the start of every prompt.
SYSTEM_PROMPT = (
    "You are a telecom network root-cause-analysis assistant. You must "
    "reason step by step over the structured evidence provided, generate "
    "multiple candidate root causes, and verify each candidate against "
    "the evidence before producing a final, explainable diagnosis. Do not "
    "speculate beyond what the evidence supports."
)

#: Instructions for the two questions of the optional model step. Each question
#: asks for one JSON object, so this must not ask for free text.
STEP_PROMPT = (
    "You are a telecom network root-cause-analysis assistant. Use only the "
    "evidence you are given, and copy names and values exactly. Never guess "
    "a missing value. Reply with the requested JSON object and nothing else."
)


def format_evidence_block(evidence: Evidence) -> str:
    """Render a single evidence item as one canonical context line."""
    attrs = ", ".join(f"{k}={v}" for k, v in evidence.attributes.items())
    parts = [
        f"[{evidence.evidence_type.value}]",
        f"entity={evidence.entity_id}",
        f"layer={'+'.join(layer.value for layer in evidence.layers)}",
        f"time={evidence.timestamp.isoformat()}",
    ]
    if attrs:
        parts.append(attrs)
    if evidence.description:
        parts.append(f"description={evidence.description!r}")
    return " ".join(parts)


#: The paper's canonical evidence blocks, with the attributes each one holds.
CANONICAL_BLOCKS = (
    ("Selected Serving Cell", ("serving_pci", "neighbor_pcis", "pci_mod_collision")),
    (
        "Bottleneck Snapshot",
        (
            "downlink_throughput_mbps",
            "serving_ss_rsrp_dbm",
            "serving_ss_sinr_db",
            "scheduled_rbs",
            "serving_gnodeb_id",
            "neighbor_rsrp_dbm",
            "neighbor_throughput_mbps",
        ),
    ),
    ("UE Global State", ("ue_speed_kmh", "ue_distance_km")),
    ("Trajectory-Level Events", ("handover_count",)),
    (
        "Serving Cell Engineering Parameters",
        (
            "mechanical_azimuth_deg",
            "mechanical_downtilt_deg",
            "digital_tilt_deg",
            "beam_scenario",
            "antenna_height_m",
            "vertical_beamwidth_deg",
        ),
    ),
)


def build_context_block(group: EvidenceGroup) -> str:
    """Render an evidence group into the paper's canonical blocks.

    Blocks and attributes always appear in the same order, and missing
    values are shown as "not available", so every incident has the same
    layout. Records with attributes or text outside the blocks are listed
    under "Other Evidence" instead of being dropped.
    """
    lines = [f"Entity: {group.entity_id}"]
    if group.window_start and group.window_end:
        lines.append(f"Window: {group.window_start.isoformat()} -> {group.window_end.isoformat()}")

    # Remember which attributes the blocks cover, to find the leftovers below.
    known = set()
    for title, keys in CANONICAL_BLOCKS:
        lines.append(f"{title}:")
        for key in keys:
            known.add(key)
            values = [str(e.get(key)) for e in group.evidences if e.get(key) is not None]
            lines.append(f"  - {key}: {', '.join(values) if values else 'not available'}")

    other = [e for e in group.evidences if e.description or set(e.attributes) - known]
    if other:
        lines.append("Other Evidence:")
        for evidence in other:
            extra = {k: v for k, v in evidence.attributes.items() if k not in known}
            lines.append(f"  - {format_evidence_block(replace(evidence, attributes=extra))}")
    return "\n".join(lines)


def build_hypothesis_prompt(
    group: EvidenceGroup, candidate_descriptions: Iterable[str]
) -> str:
    """Build a full RCA prompt that asks the model to select the most
    likely root cause from a list of candidates, given structured
    evidence — directly modeled on the paper's illustrative SEKA-FT
    input/output sample."""
    context = build_context_block(group)
    candidates = "\n".join(
        f"  {chr(ord('A') + i)}: {desc}"
        for i, desc in enumerate(candidate_descriptions)
    )
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context}\n\n"
        f"Candidate root causes:\n{candidates}\n\n"
        "Instruction: Provide step-by-step diagnostic checks, then state "
        "the final decision with supporting and contradicting evidence."
    )


def build_explanation(hypothesis: RootCauseHypothesis) -> str:
    """Build an evidence-grounded, explainable-output style narrative for
    a scored/verified hypothesis (Section 7.6)."""
    return hypothesis.explain()


def build_two_step_explanation(hypothesis: RootCauseHypothesis) -> str:
    """Explain a hypothesis in the paper's two-step format (Fig. 3):
    check results first, then the causes they rule out and the decision."""
    checks = ". ".join(f"{name}: {value}" for name, value in hypothesis.checks.items())
    # Every negative check removes the cause it stands for.
    ruled_out = [
        f"{CHECK_TO_CAUSE[name][0]} ({CHECK_TO_CAUSE[name][1]})"
        for name, value in hypothesis.checks.items()
        if not value and name in CHECK_TO_CAUSE
    ]
    step_two = f"Ruled out: {'; '.join(ruled_out)}. " if ruled_out else ""
    return (
        f"[Step 1]: {checks}.\n"
        f"[Step 2]: {step_two}Selected: {hypothesis.description}.\n"
        f"Final decision: {hypothesis.code}"
    )


def build_candidate_summary(hypotheses: list[RootCauseHypothesis]) -> str:
    """Summarize all candidates considered, including ones that were
    ultimately ruled out — supports operator trust/auditability."""
    lines = ["Candidate root causes considered:"]
    for hyp in hypotheses:
        status = "VERIFIED" if hyp.verified else "ruled out / unverified"
        lines.append(f"  - {hyp.code} ({status}, score={hyp.score:.3f}): {hyp.description}")
    return "\n".join(lines)
