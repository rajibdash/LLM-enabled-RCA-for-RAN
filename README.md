<h1 align="center">LLM-Enabled Root Cause Analysis for RAN</h1>

<p align="center"><a href="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml"><img src="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.9%2B-blue?logo=python&amp;logoColor=white" alt="Python 3.9+"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-blue" alt="License: GPL v3"></a> <a href="docs/paper/AI-ML-or-LLM-RCA.pdf"><img src="https://img.shields.io/badge/paper-IEEE%20WCM-00629B?logo=ieee" alt="Paper: IEEE WCM"></a></p>

Structured, evidence-grounded root cause analysis (RCA) for telecom RAN, 5G and
6G networks. This is a reference implementation inspired by the paper *"Large
Language Models (LLMs) for Telecom Root Cause Analysis (RCA): A Structured
Reasoning Framework for Evidence-Grounded Diagnosis"* (accepted by IEEE Wireless
Communications Magazine).

> **Core message:** LLMs are valuable for telecom RCA only when embedded in a
> structured, evidence-grounded reasoning pipeline, not as a free-form chatbot.

## Contents

- **About**
  - [Overview](#overview)
  - [Background and Key Terms](#background-and-key-terms)
  - [Objective, Purpose and Vision](#objective-purpose-and-vision)
  - [Current Status](#current-status)
  - [The Research Paper](#the-research-paper)
    - [The Problem](#the-problem)
    - [From Rules to LLMs](#from-rules-to-llms)
    - [Four Ways to Use LLMs for RCA](#four-ways-to-use-llms-for-rca)
    - [The SEKA-FT Method](#the-seka-ft-method)
    - [The Decision Path](#the-decision-path)
    - [Experiments](#experiments)
    - [Results](#results)
    - [What the Paper Leaves Open](#what-the-paper-leaves-open)
  - [From the Paper to the Code](#from-the-paper-to-the-code)
  - [How It Works](#how-it-works)
    - [Worked Example](#worked-example)
- **Using it**
  - [Quick Start](#quick-start)
  - [Usage](#usage)
  - [Input Format](#input-format)
  - [Diagnostic Checks](#diagnostic-checks)
  - [Understanding the Output](#understanding-the-output)
    - [Common Questions](#common-questions)
  - [Extending the Pipeline](#extending-the-pipeline)
  - [Docker](#docker)
  - [Building the Package](#building-the-package)
- **Assessment**
  - [Benefits for Operators](#benefits-for-operators)
  - [Advantages and Disadvantages](#advantages-and-disadvantages)
  - [Design Trade-offs](#design-trade-offs)
  - [Limitations](#limitations)
  - [Technical Debt](#technical-debt)
  - [Future Improvements](#future-improvements)
- **Reference**
  - [Repository Structure](#repository-structure)
  - [Development](#development)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [Disclaimer](#disclaimer)
  - [Authors and Credits](#authors-and-credits)
  - [License](#license)

## Overview

When a cell's throughput drops, the cause may be radio coverage, scheduling,
mobility, interference or a fault in another part of the network. Root cause
analysis (RCA) is the work of finding which one it is, using evidence spread
across alarms, performance counters (KPIs), logs, configuration and tickets.

The pipeline turns this raw telemetry into a ranked list of root causes. Each cause
comes with the checks and supporting knowledge behind it, so an operator can audit
the diagnosis before acting on it. The project is for RAN engineers and researchers
who want a small, readable codebase for studying or prototyping evidence-grounded
RCA.

**In short:**

| Question | Answer |
|---|---|
| What goes in? | A JSON file of network records for one incident |
| What happens? | The records are cleaned, combined, tested against known fault patterns and scored |
| What comes out? | A ranked list of likely causes, each with its checks, evidence and a score |
| Does it use an LLM today? | No. It uses fixed rules, and is structured so that an LLM can be added |
| Who decides what to do? | The network operator |

## Background and Key Terms

A mobile network has several parts. The **radio access network (RAN)** connects
phones to nearby base stations. The **transport network** carries traffic from base
stations to the **core network**, which manages connections and links to the
internet. A user only sees "slow data", but the fault can be in any of these parts,
and one fault often causes symptoms in several places.

| Term | Meaning |
|---|---|
| RCA | Root cause analysis: finding the underlying cause of a problem, not just its symptoms |
| UE | User equipment, such as a phone or test device |
| gNodeB | A 5G base station |
| Cell | The area served by one base station antenna sector. The *serving cell* is the one the UE is using; *neighbor cells* are nearby |
| KPI | Key performance indicator, such as download speed |
| RSRP / SINR | Signal strength / signal quality compared with interference and noise |
| Resource block (RB) | A unit of radio capacity. Fewer scheduled blocks usually means lower speed |
| Handover | Moving a connection from one cell to another |
| Downtilt | How far an antenna points downward. Too much shrinks the coverage area |
| Overshoot | A cell serving users farther away than intended |
| PCI | Physical cell identity. Nearby cells with clashing values can interfere |
| PHY, MAC/RLC, RRC | Radio protocol layers: signal transmission, scheduling and data delivery, and connection control |
| Evidence | One cleaned-up input record |
| Hypothesis / candidate | A possible root cause that still has to be checked |

## Objective, Purpose and Vision

**Objective.** Provide a small, runnable pipeline that turns RAN telemetry into
ranked root causes, with every conclusion traceable to the checks and evidence
behind it.

**Purpose.** Show in working code how the paper's structured reasoning ideas fit
together, and give engineers and researchers a base for testing their own checks,
knowledge and models.

**Vision.** RCA in which an LLM does the open-ended reasoning, while structured
evidence, explicit checks and validation keep it honest and an operator makes the
final decision. The aim is to assist network engineers, not to replace them.

## Current Status

This is an early reference implementation (version 0.1.0), suitable for learning
and prototyping. It is not ready for production use.

| Area | Status |
|---|---|
| Ingestion, correlation, reasoning and validation | Working |
| Command line and Python interface | Working |
| Automated tests and CI | Working |
| Knowledge base | Basic: seven built-in entries, looked up by tag |
| Prompt templates | Available and tested, but not used by the pipeline |
| Training examples and evaluation measures | Available as Python functions |
| Package build and Docker images | Built and tested in CI |
| LLM configuration file | Example only; not loaded by the code |
| LLM-based reasoning | Not implemented; reasoning uses fixed rules |
| SEKA-FT training code and model | Not included |
| Evaluation on TeleLogs or TelecomTS | Not done for this code |

## The Research Paper

This section summarizes the paper this project is based on, so you can follow the
ideas without reading it first. The full text is in the
[PDF](docs/paper/AI-ML-or-LLM-RCA.pdf) and on
[arXiv (2609.02805)](https://arxiv.org/abs/2609.02805).

The paper makes two contributions: an overview of how telecom RCA has evolved
towards LLMs, and **SEKA-FT** (Structured Evidence- and Knowledge-Aligned
Fine-Tuning), a method for training a small LLM to diagnose faults step by step.

### The Problem

5G and 6G networks combine radio, transport and core systems, so one fault can show
up in many places. The cost of failure is high. The paper cites the Rogers (2022),
Optus (2023) and AT&T (2024) outages, which together disconnected over 100 million
devices, blocked more than 25,000 emergency calls and caused losses above $100
million.

LLMs look promising because they can reason in several steps, combine knowledge
across network domains and explain their conclusions. Used directly, they have three
weaknesses:

1. **Unstable reasoning:** similar measurements can lead to different conclusions.
2. **Shallow correlations:** without structured evidence, the model may link
   symptoms and causes that only appear related.
3. **Hallucination:** the model may guess a cause that no KPI, topology or
   configuration data supports.

### From Rules to LLMs

| Approach | How it works | Output | Main weakness |
|---|---|---|---|
| Rule-based | Matches alarms and KPIs to known patterns and thresholds | A known fault category, or escalation to an expert | Fails on new patterns; rules are hard to maintain |
| Machine learning | Learns patterns from labeled or historical data | A predicted cause with a confidence value | Gives little reasoning; depends on its training data |
| LLM-based | Reasons over telemetry, text and domain knowledge, and can call tools | A diagnosis with evidence and suggested actions | Unreliable unless its reasoning is tied to evidence |

The paper's central point is that adding an LLM is not enough. What matters is
controlling how the model gets from evidence to a decision.

### Four Ways to Use LLMs for RCA

The paper orders these techniques by how closely they connect the model to the real
network:

| Technique | Idea | Telecom example |
|---|---|---|
| Chain-of-thought (CoT) | Reason through intermediate steps | Check the physical layer, then MAC/RLC, then RRC and handover logs |
| Retrieval-augmented generation (RAG) | Look up trusted sources before answering | Use 3GPP specifications, vendor manuals and past incidents |
| Agentic orchestration | Let the model plan and use tools, alone or as a team of agents | Run a network simulation or query an antenna optimization system |
| Reinforcement learning with verifiable rewards (RLVR) | Learn from measured outcomes | Reward a fix if KPIs improve in a digital twin |

SEKA-FT builds mainly on structured evidence and step-by-step reasoning. The paper
presents it as a practical step towards reliable LLM-based RCA.

### The SEKA-FT Method

Training data for RCA often has only a short label, such as "M3", for each case. A
small model trained on labels alone tends to learn shortcuts. SEKA-FT also teaches it
the path from evidence to decision, in three stages:

```mermaid
flowchart LR
    A[Raw telemetry] --> B["Stage 1<br/>Organize the evidence"]
    B --> C["Stage 2<br/>Run checks in order"]
    C --> D["Stage 3<br/>Explain with evidence and knowledge"]
    D --> E[Explanation and final cause]
```

| Stage | What it does | Why it helps |
|---|---|---|
| 1. Canonical context | Puts evidence into fixed blocks and removes noise | The model always sees the same kind of data in the same place |
| 2. Decision-path control | Answers simple true/false checks before choosing a cause | Rules out unsupported causes and discourages shortcuts |
| 3. Anchored explanation | Records the check results, then uses domain knowledge to narrow what is left | Conclusions can be traced to evidence |

Stage 1 uses four evidence blocks:

- **Bottleneck snapshot:** throughput, signal strength and quality, resource blocks
- **UE global state:** highest speed and greatest distance from the cell
- **Trajectory-level events:** number of handovers
- **Serving cell engineering parameters:** antenna tilt, azimuth and height

The training target holds the check results, the explanation and the final decision
as one sequence. The explanations are generated automatically from the correct label,
the check results and templates based on domain rules.

### The Decision Path

The paper starts with eight possible causes and runs four checks in order. A positive
check can identify the cause directly; a negative one removes that cause.

```mermaid
flowchart TD
    A[8 candidates] --> B{Speed too high?}
    B -- Yes --> M4[M4: UE speed]
    B -- No --> C{Too few resource blocks?}
    C -- Yes --> M1[M1: Scheduling]
    C -- No --> D{Frequent handovers?}
    D -- Yes --> M2[M2: Handovers]
    D -- No --> E{Too far from the cell?}
    E -- Yes --> M6[M6: Overshoot]
    E -- No --> F[M3, M5, M7 or M8 remain]
    F --> G[Final decision using domain knowledge]
```

If all causes are equally likely, the average number of candidates left falls from 8
to 6.25, 4.75, 3.5 and then 2.5 after each check.

In the paper's sample case, throughput drops to 420.88 Mbps, below the 600 Mbps
target. All four checks are negative, so attention turns to the antenna settings, and
the answer is M3 (excessive downtilt).

### Experiments

| Item | Details |
|---|---|
| TeleLogs | Main benchmark: drive-test KPIs, mobility data and cell engineering parameters, each with a root-cause label |
| TelecomTS | Second dataset: detailed KPI time series from a 5G lab testbed under live application traffic |
| Base model | Qwen2.5-1.5B-Instruct |
| Training | LoRA on the last four Transformer blocks, AdamW, learning rate 1e-5, 12 epochs, batch size 2 |
| Hardware | NVIDIA RTX 6000 Ada |
| Reliability | Ten runs per result, 95% confidence intervals and paired significance tests |

### Results

These results are from the paper. **They were not produced by the code in this
repository.** Higher is better, and 1.0 is perfect.

| Method | TeleLogs accuracy | TeleLogs macro-F1 | TelecomTS accuracy | TelecomTS macro-F1 |
|---|---|---|---|---|
| Prompting only, 1.5B | 0.021 ± 0.004 | 0.018 ± 0.003 | 0.033 ± 0.006 | 0.031 ± 0.005 |
| Prompting only, 7B | 0.053 ± 0.006 | 0.043 ± 0.005 | 0.041 ± 0.005 | 0.028 ± 0.003 |
| Prompting only, 32B | 0.126 ± 0.010 | 0.109 ± 0.009 | 0.061 ± 0.005 | 0.053 ± 0.004 |
| LSTM (not an LLM) | 0.132 ± 0.012 | 0.090 ± 0.011 | 0.115 ± 0.010 | 0.080 ± 0.010 |
| Fine-tuning on raw data | 0.007 ± 0.003 | 0.013 ± 0.004 | 0.050 ± 0.021 | 0.052 ± 0.016 |
| Fine-tuning + structured input | 0.256 ± 0.018 | 0.234 ± 0.016 | 0.132 ± 0.009 | 0.138 ± 0.009 |
| Fine-tuning + explanations | 0.030 ± 0.005 | 0.020 ± 0.004 | 0.047 ± 0.008 | 0.041 ± 0.008 |
| **SEKA-FT** | **0.942 ± 0.006** | **0.937 ± 0.007** | **0.647 ± 0.004** | **0.615 ± 0.005** |

*Accuracy* is the share of correct diagnoses. *Macro-F1* gives every fault type equal
weight, so rare faults count as much as common ones. "Prompting only" is called
in-context learning (ICL) in the paper, and "fine-tuning" is supervised fine-tuning
(SFT).

What the results show:

- **The parts work best together.** Structured input helps, and explanations alone do
  not. Only the full method performs well.
- **Structure beat size in these tests.** The 1.5B model with SEKA-FT far outperformed
  a 32B model that was only prompted.
- **The reasoning is consistent, not just the answer.** SEKA-FT was close to perfect
  on the intermediate checks, while the other methods were weak on most of them.
- **The remaining errors make sense.** Most involve coverage and neighbor-cell faults,
  which can produce similar signal patterns.
- **The gain holds on a second dataset, at a lower level.** Accuracy on TelecomTS is
  0.647, against 0.942 on TeleLogs. The improvement over the best baseline is
  statistically significant on both (p < 0.001).

### What the Paper Leaves Open

The evaluation covers 5G radio and observability data only. The authors list core and
transport faults, alarm topology, multi-domain faults, unseen faults and real operator
incidents as future work.

## From the Paper to the Code

This repository applies the paper's ideas as ordinary code, without training a model:

| Paper idea | Counterpart here |
|---|---|
| Canonical context | `Evidence` records, and the paper's evidence blocks in the prompt builder |
| True/false diagnostic checks | Eight checks in the reasoning engine, with an optional ordered mode |
| Knowledge-guided refinement | Knowledge base entries attached to each candidate |
| Traceable explanation | The `explain()` report lists checks, evidence and score |

The code is **not a reproduction of SEKA-FT**, because it does not include a trained
model. This table goes through the paper item by item:

| Paper item | Status | Where or why |
|---|---|---|
| Symptom: throughput below 600 Mbps | Included | Shown in each report when throughput is supplied |
| Evidence blocks (Fig. 3) | Included | `build_context_block` in [`templates.py`](src/ran_rca/prompts/templates.py) |
| Limits: 160 resource blocks, 40 km/h, 1 km | Included | [`checks.py`](src/ran_rca/reasoning/checks.py) |
| PCI mod 30 rule (M5) | Included | Calculated from the PCIs, or supplied as a flag |
| Faster neighbor cell (M7) | Included | Compares neighbor and serving throughput |
| Ordered decision path (Fig. 5f) | Included, optional | `--ordered`; the default runs every check |
| Candidate reduction, 8 to 2.5 (Fig. 5f) | Included | `average_candidates` in [`decision_path.py`](src/ran_rca/reasoning/decision_path.py) |
| Two-step explanation (Fig. 3) | Included | `build_two_step_explanation` |
| Training example format | Included | [`examples.py`](src/ran_rca/training/examples.py) |
| Accuracy, macro-F1, consistency and significance tests | Included | [`metrics.py`](src/ran_rca/evaluation/metrics.py) |
| Training settings | Recorded only | [`default.yaml`](configs/llm/default.yaml) |
| Downtilt refinement (M3) | Simplified | Uses mechanical downtilt only; the paper also considers digital tilt and height, but gives no limits |
| Knowledge grounding | Simplified | Small built-in knowledge base |
| M8 | Own definition | The paper counts an eighth candidate but does not describe it; here it means a transport bottleneck |
| Fine-tuned model, baselines and reported scores | Not included | Need the datasets, model training and a GPU |
| Agents, tool use, RLVR and image input | Not included | Reviewed in the paper, but not part of SEKA-FT |

Confidence scores and the validation stage are this project's own additions.

## How It Works

```mermaid
flowchart LR
    T[Raw telemetry] --> I[Ingestion]
    I --> C[Correlation]
    C --> R[Reasoning]
    K[Knowledge base] --> R
    R --> V[Validation]
    V --> O[Ranked diagnosis]
    O --> H[Operator review]
```

| Stage | Module | What it does |
|---|---|---|
| Ingestion | [`ingestion`](src/ran_rca/ingestion/) | Converts each record into a common `Evidence` object with a type, network layer, entity and timestamp. Unusable records are skipped and logged. |
| Correlation | [`correlation`](src/ran_rca/correlation/) | Groups evidence by network entity, starting a new group after a gap of more than 15 minutes. The pipeline then merges the groups into one incident view. |
| Retrieval | [`retrieval`](src/ran_rca/retrieval/) | Looks up supporting domain knowledge for each candidate in a small built-in knowledge base covering downtilt, handover, scheduling, interference and transport. |
| Reasoning | [`reasoning`](src/ran_rca/reasoning/) | Runs eight yes/no checks on the evidence and creates one candidate cause for each check that fires. After validation, it ranks the candidates by score. |
| Validation | [`validation`](src/ran_rca/validation/) | Lowers a candidate's score when other checks also fired or when its network layer has no evidence, then marks it verified or not. |

### Worked Example

The bundled [sample incident](tests/fixtures/sample_incident.json) is based on the
paper's example: a drive test where the download speed fell below 600 Mbps. It has
three records for `cell-0`:

| Record | Key content |
|---|---|
| Engineering parameters | Mechanical downtilt of 30 degrees |
| Drive-test KPIs | 420.88 Mbps, 177 resource blocks, 38 km/h, 0.0856 km from the cell, 1 handover |
| Alarm | "Downlink throughput below 600 Mbps threshold" |

1. **Ingestion** turns the three records into `Evidence` objects.
2. **Correlation** puts them in one group: same cell, within 10 seconds.
3. **Reasoning** runs the checks and rules out the usual suspects:

   | Question | Measured | Limit | Result |
   |---|---|---|---|
   | Was the UE moving too fast? | 38 km/h | above 40 | No |
   | Were too few resource blocks scheduled? | 177 | below 160 | No |
   | Were there too many handovers? | 1 | 3 or more | No |
   | Was the UE too far from the cell? | 0.0856 km | above 1.0 | No |
   | Is the antenna tilted too far down? | 30 degrees | above 20 | **Yes** |

   The PCIs (0 against 20 and 4) do not clash, and there is no sign of a faster
   neighbor or a transport problem, so one candidate remains: **M3, aggressive downtilt**.
4. **Retrieval** adds the knowledge base entry on downtilt and edge coverage loss.
5. **Validation** finds physical-layer evidence and no competing cause, so the score
   stays at 1.0 and the candidate is verified.
6. **The operator** reviews the report and decides whether to adjust the antenna.

## Quick Start

Requires Python 3.9 or later.

```bash
git clone https://github.com/rajibdash/LLM-enabled-RCA-for-RAN.git
cd LLM-enabled-RCA-for-RAN

python3 -m venv .venv && source .venv/bin/activate
pip install -e .

rca-pipeline tests/fixtures/sample_incident.json --incident-id demo
```

Output:

```text
Incident demo — Root Cause Analysis
Symptom: Lowest downlink throughput 420.88 Mbps, below the 600 Mbps target

#1 (score=1.000)
Root cause candidate M3: Aggressive serving-cell downtilt causes edge coverage loss
Diagnostic checks: speed_check=False, low_rb_check=False, handover_check=False, distance_check=False, downtilt_check=True, interference_check=False, neighbor_check=False, transport_check=False
Supporting evidence: Serving cell downtilt and edge coverage loss
Confidence score: 1.000 (verified=True)
```

## Usage

**Command line**

```bash
rca-pipeline path/to/evidence.json --incident-id my-incident
```

By default every check runs, and several causes can compete. Add `--ordered` to follow
the [paper's decision path](#the-decision-path), where the first positive check
settles the cause:

```bash
rca-pipeline path/to/evidence.json --ordered
```

To run from a checkout without installing the package, use
`./scripts/run_pipeline.sh`. It takes the same arguments, and runs the bundled
sample if you give none.

**Python**

```python
from ran_rca.api.pipeline import run_pipeline

records = [
    {
        "source": "engineering_db",
        "entity_id": "cell-0",
        "timestamp": "2026-01-01T00:00:00",
        "type": "engineering_parameter",
        "layer": "physical",
        "mechanical_downtilt_deg": 30,
    },
]

result = run_pipeline(records, incident_id="incident-123")
print(result.explain())

top = result.top_hypothesis
print(top.code, top.score, top.verified)
```

`explain()` returns the readable report. The candidates are also available as
objects in `result.ranked_hypotheses`, for use in your own tools. For the paper's
decision path, pass `engine=ReasoningEngine(ordered=True)`.

## Input Format

The input is a JSON list of records, or an object with a `records` list. Put one
incident in each file: all records in a run are combined into a single diagnosis,
even if they come from different cells. See
[sample_incident.json](tests/fixtures/sample_incident.json) for a full example.

| Field | Required | Description |
|---|---|---|
| `entity_id` | Yes | Affected network entity, such as a cell or site |
| `timestamp` | Yes | ISO 8601 string or Unix time |
| `source` | No | Where the record came from |
| `type` | No | `alarm`, `kpi`, `log`, `topology`, `configuration`, `ticket` or `engineering_parameter`; defaults to `kpi` |
| `layer` | No | `physical`, `mac_rlc`, `rrc`, `transport`, `core`, `configuration` or `service`; defaults to `unknown` |
| `description` | No | Free text, such as alarm details |
| Any other field | No | Kept as a telemetry attribute |

The diagnostic checks read these attributes. All are optional, and a check with no
data does not fire:

| Attribute | Unit | Used for |
|---|---|---|
| `scheduled_rbs` | Resource blocks | M1 |
| `handover_count` | Count | M2 |
| `mechanical_downtilt_deg` | Degrees | M3 |
| `ue_speed_kmh` | km/h | M4 |
| `serving_pci`, `neighbor_pcis` | Number, list of numbers | M5 |
| `pci_mod_collision` | `true` or `false` | M5, if the PCIs are not available |
| `ue_distance_km` | km | M6 |
| `downlink_throughput_mbps` | Mbps | Symptom line, M7 |
| `neighbor_throughput_mbps` | Mbps | M7 |

For M5 and M7, put the serving and neighbor values in the same record. Other
attributes, such as RSRP and SINR, are stored but not checked.

**How imperfect data is handled**

- Records without a required field, or with an invalid timestamp, are skipped with a
  logged warning.
- Times without a time zone are assumed to be UTC, and all times are converted to
  UTC. Different timestamp styles can be mixed in one file.
- Numbers stored as text, such as `"90"`, are converted. Values that are not numbers,
  such as `"n/a"`, are ignored with a logged warning.

## Diagnostic Checks

Each check asks one question a RAN engineer would ask while troubleshooting. Codes
M1 to M7 follow the paper's example case. The paper gives limits for M1, M4 and M6; it
gives none for handovers or downtilt, so those are this project's own, as is all of
M8. By default every check runs; use `--ordered` for the
paper's order.

| Code | Root cause | Fires when | Why it slows users down | Layer |
|---|---|---|---|---|
| M1 | Insufficient scheduled resource blocks | Average `scheduled_rbs` is below 160 | The UE gets too little radio capacity, for example during congestion | MAC/RLC |
| M2 | Frequent handovers | `handover_count` is 3 or more | Each cell change can briefly interrupt data | RRC |
| M3 | Aggressive serving-cell downtilt | `mechanical_downtilt_deg` is above 20 | The signal is weak at the cell edge | Physical |
| M4 | Excessive UE speed | `ue_speed_kmh` is above 40 | Fast movement makes the radio link less stable | MAC/RLC |
| M5 | PCI collision interference | A neighbor has the same PCI mod 30, or `pci_mod_collision` is `true` | A neighbor cell interferes with the serving cell | Physical |
| M6 | Serving-cell coverage overshoot | `ue_distance_km` is above 1.0 | The UE is served by a cell that is too far away | Physical |
| M7 | Faster neighboring cell | `neighbor_throughput_mbps` is above `downlink_throughput_mbps` | The UE is not on the best available cell | Physical |
| M8 | Transport-layer bottleneck | Transport evidence appears alongside another layer | The radio link may be fine, but traffic is held up behind it | Transport |

**Layer** is where validation expects to find evidence for that cause. A cause can
fire without it, but it will score lower and will not be verified, so set the
`layer` field on your records.

M8 only shows that transport evidence is present, not that the transport network is
faulty. Treat it as a prompt to look there.

If no check fires, the pipeline returns a low-confidence `M0` (undetermined)
result instead of guessing. To tune the numeric thresholds, pass a
`DiagnosticThresholds` object to
[`ReasoningEngine`](src/ran_rca/reasoning/engine.py).

## Understanding the Output

Each candidate in the report includes:

- **Root cause candidate:** the code and description of the suspected cause
- **Diagnostic checks:** the result of every check, including those that ruled causes out
- **Supporting evidence:** titles of the knowledge base entries behind the cause
- **Contradicting evidence:** reasons to doubt it, shown only when there are any
- **Confidence score:** a value from 0 to 1, and whether the candidate was verified

A candidate starts at 1.0. It loses 0.15 for each other check that fired, and 0.2
if there is no evidence from its own network layer. It is verified if it scores at
least 0.5 and has no contradicting evidence. The score is a rule-based indicator,
not a probability.

For example, this record triggers three checks at once:

```json
[
  {
    "source": "drive_test",
    "entity_id": "cell-7",
    "timestamp": "2026-01-01T00:00:00",
    "type": "kpi",
    "layer": "mac",
    "ue_speed_kmh": 62,
    "scheduled_rbs": 120,
    "handover_count": 4
  }
]
```

The result keeps all three candidates and shows that the evidence is ambiguous:

```text
Incident ambiguous — Root Cause Analysis

#1 (score=0.700)
Root cause candidate M4: Excessive UE mobility speed degrades throughput
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, neighbor_check=False, transport_check=False
Supporting evidence: Frequent handovers and mobility-driven degradation
Confidence score: 0.700 (verified=True)

#2 (score=0.700)
Root cause candidate M1: Insufficient scheduled resource blocks
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, neighbor_check=False, transport_check=False
Supporting evidence: Insufficient scheduled resource blocks
Confidence score: 0.700 (verified=True)

#3 (score=0.500)
Root cause candidate M2: Frequent handovers destabilize the connection
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, neighbor_check=False, transport_check=False
Supporting evidence: Frequent handovers and mobility-driven degradation
Contradicting evidence: No direct evidence observed at layer 'rrc'
Confidence score: 0.500 (verified=False)
```

M2 is not verified because handovers belong to the RRC layer, and the only record
came from the MAC layer. More evidence from that layer would help settle it.

### Common Questions

| What you see | What it means |
|---|---|
| `no root cause candidates found` | No usable records were left. Check that each has an `entity_id` and a valid `timestamp` |
| `M0`, score 0.100 | Records were read, but no check fired. Check the attribute names and units |
| `verified=False` | There is no evidence from the cause's own layer, or too many checks fired at once |
| Several causes with equal scores | The evidence fits more than one cause. Collect more data before deciding |
| `Skipping unparsable ingestion record` | A record was left out; the message says why |
| `Ignoring non-numeric` | One value could not be read as a number; the rest of the record was still used |

## Extending the Pipeline

**Tune the thresholds and add knowledge.** Pass your own engine to `run_pipeline`:

```python
from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.retrieval.documents import KnowledgeDocument
from ran_rca.retrieval.retriever import KnowledgeBase

knowledge = KnowledgeBase()
knowledge.add(
    KnowledgeDocument(
        doc_id="site-guide-downtilt",
        title="Site guide: downtilt limits",
        text="Review any mechanical downtilt above 12 degrees.",
        tags=["downtilt"],
    )
)

engine = ReasoningEngine(
    knowledge_base=knowledge,
    thresholds=DiagnosticThresholds(aggressive_downtilt_deg=12),
)

records = [
    {
        "entity_id": "cell-0",
        "timestamp": "2026-01-01T00:00:00",
        "layer": "physical",
        "mechanical_downtilt_deg": 15,
    },
]
print(run_pipeline(records, engine=engine).explain())
```

**Add a diagnostic check.** Add the test to `run_diagnostic_checks` in
[`checks.py`](src/ran_rca/reasoning/checks.py), and its root cause to
`CHECK_TO_CAUSE` in [`causes.py`](src/ran_rca/reasoning/causes.py).

**Connect an LLM.** `build_hypothesis_prompt` in
[`templates.py`](src/ran_rca/prompts/templates.py) turns correlated evidence and a
list of candidate causes into a prompt. Send it to your model, convert the answer
into `RootCauseHypothesis` objects, and keep the validation stage. Validation
relies on each hypothesis's `checks`, so fill those in from
`run_diagnostic_checks`.

**Prepare training data.** `build_training_example` creates examples in the paper's
format, and `write_jsonl` saves them:

```python
from ran_rca.correlation.correlator import correlate_by_entity
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.training.examples import build_training_example

records = [{"entity_id": "cell-0", "timestamp": 0, "ue_speed_kmh": 62}]
group = correlate_by_entity(normalize_records(records))["cell-0"][0]
example = build_training_example("example-1", group, label="M4")
print(example["explanation"])
```

**Evaluate a model.** Compare predictions with known causes, using the paper's
measures:

```python
from ran_rca.evaluation import metrics

labels = ["M1", "M3", "M4", "M4"]
predictions = ["M1", "M3", "M4", "M2"]
print(metrics.accuracy(labels, predictions))
print(metrics.macro_f1(labels, predictions))
```

## Docker

You need [Docker](https://docs.docker.com/get-docker/). The `Dockerfile` can build two
images:

| Image | Contents | Use it to |
|---|---|---|
| `ran-rca` (default) | The installed `rca-pipeline` command | Diagnose incidents |
| `ran-rca-project` | The full project: source, tests, docs, scripts and notebook file | Develop and run the tests |

**Command image**

```bash
docker build -t ran-rca .

# Run the bundled sample
docker run --rm ran-rca

# Run your own file, evidence.json, from the current folder
docker run --rm -v "$PWD:/data:ro" ran-rca evidence.json --incident-id my-incident
```

**Full project image**

```bash
docker build -t ran-rca-project --target project .

# Run the tests
docker run --rm ran-rca-project

# Open a shell inside the project
docker run --rm -it ran-rca-project bash
```

Both images use Python 3.13 and run as a non-root user. To use another version, add
`--build-arg PYTHON_VERSION=3.12`. The images are not published to a registry, so
build them locally.

## Building the Package

Build the installable package from the repository root:

```bash
python -m pip install build
python -m build
```

This creates two files in `dist/`:

| File | Purpose |
|---|---|
| `llm_enabled_rca_for_ran-0.1.0-py3-none-any.whl` | Wheel: the ready-to-install package |
| `llm_enabled_rca_for_ran-0.1.0.tar.gz` | Source distribution |

Install the wheel in any environment with Python 3.9 or later:

```bash
pip install dist/llm_enabled_rca_for_ran-0.1.0-py3-none-any.whl
rca-pipeline path/to/evidence.json
```

To release a new version, change `version` in [`pyproject.toml`](pyproject.toml) and
build again. The package is not published on PyPI. Each CI run also builds it and
attaches the files to the run as `python-package`.

## Benefits for Operators

This approach is designed to help operations teams in the following ways. These are
design goals; they have not been measured in a live network.

- **Faster first look:** the most likely causes are listed first, so engineers know
  where to start.
- **Consistent diagnosis:** the same evidence always gives the same result,
  whoever is on shift.
- **Auditable decisions:** each report shows which checks fired, which did not, and
  what supports or contradicts each cause.
- **Visible uncertainty:** competing causes stay in the report instead of being
  hidden behind a single answer.
- **Shared knowledge:** troubleshooting know-how can be stored as checks and
  knowledge base entries instead of staying with individual experts.
- **Operator control:** the pipeline recommends and people decide.

## Advantages and Disadvantages

| Advantages | Disadvantages |
|---|---|
| Gives repeatable results that are easy to explain | Finds only the causes it has rules for |
| Runs locally without a GPU, a model or an external service | Lacks the flexible reasoning an LLM could add |
| Is small enough to read and change quickly | Is not built for large volumes or live data feeds |
| Accepts alarms, KPIs, logs and other records in one format | Needs data mapped to its expected field names first |
| Says when it cannot identify a cause | Uses example thresholds that need tuning for each network |

## Design Trade-offs

| Design choice | Pros | Cons |
|---|---|---|
| Separate stages for each step | Each stage can be tested or replaced alone | More structure than a single script needs |
| Rules before an LLM | Predictable, and a baseline to compare a model against | New faults need new rules |
| Yes/no checks | Easy to read and audit | A value just under a threshold counts the same as a normal one |
| Fixed scoring penalties | Simple to follow by hand | Not calibrated, so scores are not probabilities |
| In-memory knowledge base | No database to set up | Does not scale, and additions are lost when the program ends |
| One merged view per incident | Combines evidence across cells and layers | Unrelated events in the same input can be mixed together |
| Operator makes the final decision | Safer, and builds trust | No automatic repair |

## Limitations

- It can only find the causes listed under [Diagnostic Checks](#diagnostic-checks).
- The built-in knowledge base is a small sample. It does not search 3GPP
  specifications, vendor manuals or past incidents.
- Knowledge base entries explain a cause but do not affect its score.
- Alarm text, log messages and ticket notes are stored but not analyzed. Only the
  numeric and true/false fields listed under Diagnostic Checks are used.
- It analyzes one incident at a time from a file, not a continuous feed.
- Its accuracy has not been measured on real or benchmark data.

## Technical Debt

Known issues in the current code:

| Issue | Effect |
|---|---|
| Time-window groups are merged again before reasoning | Events months apart, or from different cells, are diagnosed together |
| Unknown record types are treated as KPIs | Mislabeled data goes unnoticed |
| Scoring penalties are fixed in the code | They cannot be tuned like the thresholds |
| PyYAML is a dependency but is not used | An unnecessary install |
| Dependencies are listed in both `pyproject.toml` and `requirements.txt` | The two lists can drift apart |
| CI has no linting or type checking | Style and type errors can slip through |

## Future Improvements

**Near term**

- Diagnose each entity and time window separately
- Add JSON output for use by other tools
- Add linting and type checking to CI

**Medium term**

- Connect an LLM through the existing prompt templates, keeping validation in place
- Load the LLM settings from the configuration file
- Replace the sample knowledge base with search over specifications and past incidents
- Measure accuracy on TeleLogs and TelecomTS

**Long term**

- Cover core and transport network faults in more depth
- Use operator feedback to improve thresholds, knowledge and models
- Let the system test its own hypotheses with simulators or network tools

These are ideas, not commitments, and have no fixed dates.

## Repository Structure

```text
LLM-enabled-RCA-for-RAN/
├── .github/workflows/ci.yml      # CI: tests and smoke runs
├── README.md
├── LICENSE
├── Dockerfile                    # Command image and full project image
├── .dockerignore
├── MANIFEST.in                   # Extra files for the source package
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── llm/default.yaml          # Example LLM configuration
├── docs/
│   ├── architecture.md           # Module-level architecture
│   ├── rca-workflow.md           # End-to-end runtime workflow
│   └── paper/
│       ├── AI-ML-or-LLM-RCA.md   # Paper notes & this project's design
│       └── AI-ML-or-LLM-RCA.pdf  # Source paper (primary reference)
├── notebooks/
│   └── experiments.ipynb         # Lightweight experimentation notebook
├── scripts/
│   └── run_pipeline.sh           # Run the pipeline from the command line
├── src/
│   └── ran_rca/                  # Python package
│       ├── common/               # Shared data models (Evidence, RootCauseHypothesis, ...)
│       ├── ingestion/            # Normalizes heterogeneous telemetry
│       ├── correlation/          # Cross-layer / cross-time evidence correlation
│       ├── retrieval/            # Knowledge base retrieval (RAG-style grounding)
│       │   ├── documents.py      # Knowledge entries
│       │   └── retriever.py      # Search and lookup
│       ├── prompts/              # Prompt templates / explanation builders
│       ├── reasoning/            # Candidate root-cause generation & ranking
│       │   ├── checks.py         # True/false diagnostic checks and thresholds
│       │   ├── causes.py         # Root-cause catalogue
│       │   ├── decision_path.py  # The paper's ordered checks
│       │   └── engine.py         # Candidate generation and ranking
│       ├── validation/           # Evidence-grounded hypothesis verification
│       ├── training/             # Training examples in the paper's format
│       ├── evaluation/           # Accuracy, macro-F1 and significance tests
│       └── api/                  # Pipeline entry point & CLI
│           ├── pipeline.py       # run_pipeline()
│           └── cli.py            # rca-pipeline command
└── tests/
    ├── fixtures/                 # Sample evidence data
    ├── test_ingestion.py         # Data ingestion
    ├── test_correlation.py       # Correlation across evidence
    ├── test_reasoning.py         # Root cause reasoning
    ├── test_validation.py        # Evidence-grounded verification
    ├── test_paper_alignment.py   # Decision path, PCI rule, M7 and evidence blocks
    ├── test_training_and_evaluation.py  # Training examples and metrics
    ├── test_messy_input.py       # Mixed timestamps and badly formatted values
    ├── test_cli.py               # Command-line interface
    └── test_pipeline.py          # End-to-end smoke test
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The [CI workflow](.github/workflows/ci.yml) runs the tests and a sample diagnosis
on Python 3.9, 3.12 and 3.15 for every pull request and every push to `main`. It also
builds the package and both Docker images.

## Documentation

- [Architecture](docs/architecture.md): how each module works
- [RCA workflow](docs/rca-workflow.md): the nine-stage workflow and how it maps to the code
- [Paper notes](docs/paper/AI-ML-or-LLM-RCA.md): a detailed account of the paper, plus this project's own design notes
- [Paper (PDF)](docs/paper/AI-ML-or-LLM-RCA.pdf): the original source, also on [arXiv](https://arxiv.org/abs/2609.02805)

## Contributing

Bug reports and pull requests are welcome. Please run `pytest` before opening a pull
request, and add tests for any change in behavior. The
[technical debt](#technical-debt) list is a good place to start.

## Disclaimer

- This software is for research and education. It is provided without warranty, as
  described in the [license](LICENSE).
- Its output is a suggestion, not a confirmed diagnosis. A qualified engineer should
  review it before any change is made to a network.
- Do not rely on it for emergency services or other safety-critical decisions.
- Remove subscriber data and confidential network details from any files you share
  in issues or pull requests.

## Authors and Credits

- **This repository:** created and maintained by Rajib Dash.
- **The paper and SEKA-FT:** Hao Zhou, Mandar Kulkarni, Hao Chen, Yan Xin and Charlie
  (Jianzhong) Zhang, Samsung Research America. If you use their method or results,
  please cite [their paper](https://arxiv.org/abs/2609.02805).

## License

The code is licensed under the [GNU General Public License v3.0](LICENSE). You may
use, change and share it, including commercially. If you distribute it or a modified
version, you must provide the source code under the same license.

The paper is a separate work by its authors and may be subject to its own copyright
terms.
