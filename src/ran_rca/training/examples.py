# Author: Rajib Dash
"""Build SEKA-FT style training examples (Fig. 3 and Section 4 of the notes).

Each example pairs a canonical input with a structured target: the four
check results, a knowledge-guided refinement and the final decision. As in
the paper, targets are generated from the correct label, the check results
and domain-rule templates. This module prepares data only;
``finetune.py`` trains a model.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from ran_rca.common.models import EvidenceGroup
from ran_rca.prompts.templates import build_context_block
from ran_rca.reasoning.causes import CHECK_TO_CAUSE
from ran_rca.reasoning.checks import DiagnosticThresholds, run_diagnostic_checks
from ran_rca.reasoning.decision_path import ORDERED_CHECKS

#: The seven candidate causes, worded as in the paper's sample case.
PAPER_CANDIDATES = {
    "M1": "Average scheduled RBs are below 160, affecting throughput.",
    "M2": "Frequent handovers degrade performance.",
    "M3": "The serving cell's downtilt angle is too large, causing weak coverage at the far end.",
    "M4": "Test vehicle speed exceeds 40 km/h, impacting user throughput.",
    "M5": "Neighbor cell and serving cell have the same PCI mod 30, leading to interference.",
    "M6": "The serving cell's coverage distance exceeds 1 km, resulting in over-shooting.",
    "M7": "A neighboring cell provides higher throughput.",
}


#: With the cause that TeleLogs has as its eighth.
CASE_CANDIDATES = PAPER_CANDIDATES | {
    "R25": "Non-colocated co-frequency neighboring cells cause severe overlapping coverage."
}


def build_task(candidates: Mapping[str, str], context: str) -> str:
    """Return the question: the task, the possible causes and the evidence."""
    options = "\n".join(f"{code}: {text}" for code, text in candidates.items())
    return (
        "Analyze the 5G wireless network data and engineering parameters. Identify "
        "the reason for the throughput degradation. From the following "
        f"{len(candidates)} potential root causes, select the most likely one.\n"
        f"{options}\n\n{context}\n\n"
        "Instruction: Provide an explanation with analyses and the final_decision "
        "with the root cause number."
    )


def build_explanation(checks: Mapping[str, bool], label: str, candidates: Mapping[str, str]) -> str:
    """Return the paper's two steps: check results, then what they rule out."""
    # The checks appear in the order the paper asks them.
    step_one = " ".join(f"{name}: {checks[name]}." for name in ORDERED_CHECKS)
    ruled_out = [
        CHECK_TO_CAUSE[name][0]
        for name in ORDERED_CHECKS
        if not checks[name] and CHECK_TO_CAUSE[name][0] != label
    ]
    step_two = f"Ruled out: {', '.join(ruled_out)}. " if ruled_out else ""
    return f"[Step 1]: {step_one} [Step 2]: {step_two}{candidates[label]}"


def build_training_example(
    example_id: str,
    group: EvidenceGroup,
    label: str,
    thresholds: DiagnosticThresholds | None = None,
) -> dict[str, str]:
    """Return one example with ``id``, ``input_text``, ``explanation`` and
    ``final_decision``. ``label`` is the correct cause, ``M1`` to ``M7``."""
    if label not in PAPER_CANDIDATES:
        raise ValueError(f"unknown root-cause label {label!r}")
    checks = run_diagnostic_checks(group, thresholds)
    return {
        "id": example_id,
        "input_text": build_task(PAPER_CANDIDATES, build_context_block(group)),
        "explanation": build_explanation(checks, label, PAPER_CANDIDATES),
        "final_decision": label,
    }


def write_jsonl(examples: Iterable[dict[str, str]], path: str) -> int:
    """Write examples as JSON Lines and return how many were written."""
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
    return count
