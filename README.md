<h1 align="center">LLM-Enabled Root Cause Analysis for RAN</h1>

<p align="center"><a href="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml"><img src="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue?logo=python&amp;logoColor=white" alt="Python 3.12+"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-blue" alt="License: GPL v3"></a> <a href="docs/paper/AI-ML-or-LLM-RCA.pdf"><img src="https://img.shields.io/badge/paper-IEEE%20WCM-00629B?logo=ieee" alt="Paper: IEEE WCM"></a></p>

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
    - [Work Items](#work-items)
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

These are general definitions, not quotations from the paper.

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

This is an early reference implementation (version 0.1.0), suitable for learning and
prototyping. The rule-based pipeline is complete and tested. The LLM part is prepared
but not built, and nothing has been tested on live network data, so it is not ready
for production use.

### Work Items

✅ Done · 🟡 Partly done · ❌ Not done

**Pipeline**

| Work item | Status | Notes |
|---|---|---|
| Ingestion with cleaning of messy data | ✅ Done | Mixed timestamps, numbers as text, unknown types and layers |
| Correlation by entity and time | ✅ Done | Each cell and time window gets its own diagnosis |
| Diagnostic checks M1 to M8 | ✅ Done | M8 is this project's own definition |
| The paper's ordered decision path | ✅ Done | Optional, with `--ordered` |
| Validation and scoring | ✅ Done | Penalties can be changed |
| Settings file | ✅ Done | Thresholds, scoring, time window and knowledge |
| Text and JSON reports | ✅ Done | |
| Knowledge base | 🟡 Partly done | Seven built-in entries plus your own; no search over specifications or manuals |
| Downtilt check (M3) | 🟡 Partly done | Mechanical tilt only; digital tilt and height are not used |
| Analysis of alarm, log and ticket text | ❌ Not done | The text is stored but not interpreted |
| Live data feeds | ❌ Not done | Input is a file |

**LLM and the paper's experiments**

| Work item | Status | Notes |
|---|---|---|
| Prompts with the paper's evidence blocks | ✅ Done | Not used by the pipeline itself |
| Training examples in the paper's format | ✅ Done | Prepares data only |
| Evaluation measures and significance tests | ✅ Done | |
| LLM connected to the pipeline | ❌ Not done | [`default.yaml`](configs/llm/default.yaml) is an example and is not loaded |
| SEKA-FT model training | ❌ Not done | Needs the datasets and a GPU |
| Evaluation on TeleLogs and TelecomTS | ❌ Not done | The accuracy of this code is unknown |
| Baselines from the paper | ❌ Not done | |
| Agents, tool use and RLVR | ❌ Not done | Reviewed in the paper, not part of SEKA-FT |

**Project**

| Work item | Status | Notes |
|---|---|---|
| Automated tests | ✅ Done | 117 tests, on Python 3.12 to 3.15 |
| Linting and type checks | ✅ Done | Run in CI |
| Python package build | ✅ Done | Built and installed in CI |
| Docker images | ✅ Done | Built and run in CI |
| Paper summary with all figures | ✅ Done | |
| Publishing to PyPI or a container registry | ❌ Not done | Build locally for now |

## The Research Paper

This section summarizes the paper this project is based on, so you can follow the
ideas without reading it first. The full text is in the
[PDF](docs/paper/AI-ML-or-LLM-RCA.pdf) and on
[arXiv (2609.02805)](https://arxiv.org/abs/2609.02805). All figures in this section
come from the paper, which its authors released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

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

<p align="center"><a href="docs/paper/figures/fig1-rca-approaches.png"><img src="docs/paper/figures/fig1-rca-approaches.png" alt="One trouble report processed by a rule-based engine, a machine learning model and an LLM, each with a different kind of output" width="100%"></a></p>

**Figure 1. Three ways to diagnose the same problem.** One trouble report, at the top,
goes to three systems. It combines alarms, KPIs, context such as cell ID and time, and
an operator's note about video lag in a stadium.

- **Left, rule-based:** a pattern matcher compares the report with known signatures. A
  match gives a known cause; anything new is escalated to an expert.
- **Middle, machine learning:** a model trained offline returns a predicted cause, a
  confidence value and other likely causes, but little explanation.
- **Right, LLM-based:** the model reasons step by step, looks up documents and past
  tickets, and can query tools. Its report includes evidence and suggested actions.

| Approach | How it works | Output | Main weakness |
|---|---|---|---|
| Rule-based | Matches alarms and KPIs to known patterns and thresholds | A known fault category, or escalation to an expert | Fails on new patterns; rules are hard to maintain |
| Machine learning | Learns patterns from labeled or historical data | A predicted cause with a confidence value | Gives little reasoning; depends on its training data |
| LLM-based | Reasons over telemetry, text and domain knowledge, and can call tools | A diagnosis with evidence and suggested actions | Unreliable unless its reasoning is tied to evidence |

The paper's central point is that adding an LLM is not enough. What matters is
controlling how the model gets from evidence to a decision.

### Four Ways to Use LLMs for RCA

<p align="center"><a href="docs/paper/figures/fig2-llm-techniques.png"><img src="docs/paper/figures/fig2-llm-techniques.png" alt="Four columns showing the steps of chain-of-thought, retrieval-augmented generation, agentic orchestration and verifiable reasoning" width="100%"></a></p>

**Figure 2. Four LLM techniques, from least to most connected to the real network.**
Read each column from top to bottom:

- **Chain-of-thought** works through the network layers inside the model.
- **Retrieval** adds outside documents before the model answers.
- **Agents** call tools such as a network simulator and react to the feedback.
- **RLVR** forms a loop: the model proposes an action, a digital twin or network tries
  it, and the change in KPIs becomes the reward.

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

<p align="center"><a href="docs/paper/figures/fig4-seka-ft-framework.png"><img src="docs/paper/figures/fig4-seka-ft-framework.png" alt="The three stages of SEKA-FT, from raw telemetry to a structured explanation and final decision" width="100%"></a></p>

**Figure 4. The SEKA-FT framework, read from left to right.**

- **Input:** large tables of telemetry, usually with only one label per case.
- **Stage 1** sorts the evidence into fixed blocks (1A) and filters out noise (1B).
- **Stage 2** shows a tree of possible reasoning paths. The true/false checks cut
  branches until few candidates remain, ending in M3 in this example.
- **Stage 3** turns the check results (layer 1) and domain knowledge (layer 2) into the
  explanation used for training.
- **Bottom arrow:** the intended effect of each stage, from less varied input to
  explainable results.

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

<p align="center"><a href="docs/paper/figures/fig3-sample-input-output.png"><img src="docs/paper/figures/fig3-sample-input-output.png" alt="The paper's sample case, with the evidence blocks as input and a two-step explanation and final decision as output" width="100%"></a></p>

**Figure 3. One training example.** The upper part is the input: the task, seven
possible causes and the measured evidence in its fixed blocks. The lower part is what
the model learns to write: the four check results (Step 1), what they rule out (Step 2)
and the final decision, M3. This repository's
[sample incident](tests/fixtures/sample_incident.json) uses measurements from this case. The
alarm record and the timestamps in it were added by this project.

The training target holds the check results, the explanation and the final decision
as one sequence. The explanations are generated automatically from the correct label,
the check results and templates based on domain rules.

### The Decision Path

The paper starts with eight possible causes and runs four checks in order. A positive
check can identify the cause directly; a negative one removes that cause.

<p align="center"><a href="docs/paper/figures/fig5f-candidate-reduction.png"><img src="docs/paper/figures/fig5f-candidate-reduction.png" alt="Flowchart of the four ordered checks, next to a line falling from 8 candidates to 1" width="100%"></a></p>

**Figure 5(f). How the checks narrow the search.** On the left, each check either names
a cause (M4, M1, M2 or M6) or passes the case on. If all four are negative, M3, M5, M7
and M8 remain for the final step. On the right is the average number of candidates left
after each check.

If all causes are equally likely, the average number of candidates left falls from 8
to 6.25, 4.75, 3.5 and then 2.5 after each check.

In the paper's sample case, throughput drops to 420.88 Mbps, below the 600 Mbps
limit used in the task. All four checks are negative, so attention turns to the antenna settings, and
the answer is M3 (excessive downtilt).

### Experiments

| Item | Details |
|---|---|
| TeleLogs | Main benchmark: drive-test KPIs, mobility data and cell engineering parameters, each with a root-cause label |
| TelecomTS | Second dataset: detailed KPI time series from a 5G lab testbed under live application traffic |
| Base model | Qwen2.5-1.5B-Instruct |
| Compared with | Prompting only (1.5B, 7B and 32B models), an LSTM, and three fine-tuning variants: raw data, structured input only, and explanations only |
| Training | LoRA on the last four Transformer blocks, AdamW, learning rate 1e-5, 12 epochs, batch size 2, sequences up to 2,048 tokens, bf16 precision |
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

**The same results as charts**

These charts show TeleLogs results. Use the table above for exact values: some bars in
the paper's charts differ slightly from it. For example, the 32B accuracy bar is drawn at
about 0.10, while the table says 0.126. Values marked "about" below were read from the
charts by eye.

<p align="center"><a href="docs/paper/figures/fig5a-method-comparison.png"><img src="docs/paper/figures/fig5a-method-comparison.png" alt="Bar chart of accuracy and macro-F1 for five methods, with SEKA-FT far above the rest" width="100%"></a></p>

**Figure 5(a). Comparison of methods.** Dark bars are accuracy and light bars are
macro-F1. Structured input alone gives a modest gain. The full SEKA-FT method stands far
above all the others.

<p align="center"><a href="docs/paper/figures/fig5b-convergence.png"><img src="docs/paper/figures/fig5b-convergence.png" alt="Line chart of scores over 12 epochs for four training methods" width="100%"></a></p>

**Figure 5(b). Learning over time.** Solid lines are accuracy and dashed lines are
macro-F1. SEKA-FT starts at about 0.65, passes 0.8 by the third epoch and ends at its
highest level. Structured input stays below 0.3, and the other two stay near zero.

<p align="center"><a href="docs/paper/figures/fig5c-model-size.png"><img src="docs/paper/figures/fig5c-model-size.png" alt="Bar chart of prompted 1.5B, 7B and 32B models next to the 1.5B SEKA-FT model" width="100%"></a></p>

**Figure 5(c). Effect of model size.** Larger prompted models do slightly better, but
even the 32B model stays far below the 1.5B model trained with SEKA-FT.

<p align="center"><a href="docs/paper/figures/fig5d-path-consistency.png"><img src="docs/paper/figures/fig5d-path-consistency.png" alt="Bar chart of the consistency of four diagnostic checks for four training methods" width="100%"></a></p>

**Figure 5(d). Consistency of the reasoning.** Each color is one diagnostic check:
overshoot, handovers, speed and resource blocks. SEKA-FT is close to 1.0 on all four.
Structured input does well only on the speed check.

<p align="center"><a href="docs/paper/figures/fig5e-accuracy-by-cause.png"><img src="docs/paper/figures/fig5e-accuracy-by-cause.png" alt="Line chart of accuracy for eight root-cause classes, C1 to C8, over 12 episodes" width="100%"></a></p>

**Figure 5(e). Accuracy for each root cause.** Each line is one cause, C1 to C8, over 12
episodes. C2 and C8 are almost perfect throughout. C3 and C4 start near zero and improve
quickly, while C1 drops before recovering. C3 and C1 finish lowest, at about 0.8 and 0.85.
The paper does not say how C1 to C8 match the M codes.

What the results show:

- **The parts work best together.** Structured input helps, and explanations alone do
  not. Only the full method performs well.
- **Structure beat size in these tests.** The 1.5B model with SEKA-FT far outperformed
  a 32B model that was only prompted.
- **The reasoning is consistent, not just the answer.** SEKA-FT was close to perfect
  on the intermediate checks, while the other methods were weak on most of them.
- **The checks were not tuned to the test.** They follow the original fault definitions,
  such as speed above 40 km/h.
- **The remaining errors make sense.** Most involve coverage and neighbor-cell faults,
  which can produce similar signal patterns.
- **The gain holds on a second dataset, at a lower level.** Accuracy on TelecomTS is
  0.647, against 0.942 on TeleLogs. The improvement over the best baseline is
  statistically significant on both (p < 0.001).

### What the Paper Leaves Open

The second dataset tests whether the method works beyond the TeleLogs format, but the
evaluation still covers 5G radio and observability data only. The authors list core and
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
| Correlation | [`correlation`](src/ran_rca/correlation/) | Separates evidence by network entity and time, starting a new incident after a gap of more than 15 minutes. Settings such as antenna tilt carry over to later incidents. |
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

Requires Python 3.12 or later.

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
Affected: cell-0
Period: 2026-01-01T00:00:05+00:00 to 2026-01-01T00:00:10+00:00
Symptom: Lowest downlink throughput 420.88 Mbps, below the 600 Mbps threshold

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

| Option | Effect |
|---|---|
| `--incident-id NAME` | Name shown in the report |
| `--ordered` | Follow the [paper's decision path](#the-decision-path): the first positive check settles the cause. By default every check runs and several causes can compete |
| `--combine` | Treat all records as one incident instead of separating them by entity and time |
| `--config FILE` | Use a settings file, such as [`pipeline.yaml`](configs/pipeline.yaml) |
| `--json` | Print the result as JSON for use in other tools |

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

`run_pipeline` treats all records as one incident. To separate them by entity and time,
as the command does, use `run_incidents`. It takes the same arguments and returns a list
of results.

## Input Format

The input is a JSON list of records, or an object with a `records` list. See
[sample_incident.json](tests/fixtures/sample_incident.json) for a full example.

| Field | Required | Description |
|---|---|---|
| `entity_id` | Yes | Affected network entity, such as a cell or site |
| `timestamp` | Yes | ISO 8601 string or Unix time |
| `source` | No | Where the record came from |
| `type` | No | `alarm`, `kpi`, `log`, `topology`, `configuration`, `ticket` or `engineering_parameter`; defaults to `kpi` |
| `layer` | No | `physical`, `mac_rlc`, `rrc`, `transport`, `core`, `configuration` or `service`; defaults to `unknown`. Use a list if the record covers several |
| `description` | No | Free text, such as alarm details |
| Any other field | No | Kept as a telemetry attribute |

**How records are grouped**

- Each `entity_id` is diagnosed separately. A gap of more than 15 minutes between its
  records starts a new incident.
- Records of type `configuration`, `topology` and `engineering_parameter` describe
  settings that stay in force. The latest value is used for every later incident of
  that entity.
- If records from different entities belong together, such as a cell and the transport
  link behind it, use `--combine` to diagnose them as one incident.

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
- An unrecognized `type` or `layer` is kept as `unknown` and logged.

## Diagnostic Checks

Each check asks one question a RAN engineer would ask while troubleshooting. Codes
M1 to M7 follow the paper's example case. The
explanations in the "why" column are general radio knowledge, not statements from the
paper. The paper gives limits for M1, M4 and M6; it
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
`layer` field on your records. If one record holds data from several layers, list
them all, for example `"layer": ["physical", "mac_rlc", "rrc"]`.

M8 only shows that transport evidence is present, not that the transport network is
faulty. Treat it as a prompt to look there.

If no check fires, the pipeline returns a low-confidence `M0` (undetermined)
result instead of guessing. To tune the numeric thresholds, pass a
`DiagnosticThresholds` object to
[`ReasoningEngine`](src/ran_rca/reasoning/engine.py).

## Understanding the Output

Each report starts with the affected entity, the period covered and the throughput
symptom, if throughput was supplied. Each candidate then includes:

- **Root cause candidate:** the code and description of the suspected cause
- **Diagnostic checks:** the result of every check, including those that ruled causes out
- **Supporting evidence:** titles of the knowledge base entries behind the cause
- **Contradicting evidence:** reasons to doubt it, shown only when there are any
- **Confidence score:** a value from 0 to 1, and whether the candidate was verified

A candidate starts at 1.0. It loses 0.15 for each other check that fired, and 0.2
if there is no evidence from its own network layer. It is verified if it scores at
least 0.5 and has no contradicting evidence. These values can be changed in the
[settings file](configs/pipeline.yaml). The score is a rule-based indicator,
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
Affected: cell-7
Period: 2026-01-01T00:00:00+00:00 to 2026-01-01T00:00:00+00:00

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
is labeled as MAC. If the record also holds RRC data, as here, label it
`"layer": ["mac", "rrc"]`.

### Common Questions

| What you see | What it means |
|---|---|
| `no root cause candidates found` | No usable records were left. Check that each has an `entity_id` and a valid `timestamp` |
| `M0`, score 0.100 | Records were read, but no check fired. Check the attribute names and units |
| `verified=False` | No record is labeled with the cause's own layer, or too many checks fired at once |
| Several causes with equal scores | The evidence fits more than one cause. Collect more data before deciding |
| `Skipping unparsable ingestion record` | A record was left out; the message says why |
| `Ignoring non-numeric` | One value could not be read as a number; the rest of the record was still used |

## Extending the Pipeline

**Change the settings without code.** Copy [`pipeline.yaml`](configs/pipeline.yaml),
edit the thresholds, scoring, time window or knowledge entries, and pass it to the
command. Misspelled settings are reported as errors:

```bash
rca-pipeline path/to/evidence.json --config my-settings.yaml
```

**Change them in Python.** Pass your own engine to `run_pipeline`:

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

Both images use Python 3.12 and run as a non-root user. To use another version, add
`--build-arg PYTHON_VERSION=3.13`. The images are not published to a registry, so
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

Install the wheel in any environment with Python 3.12 or later:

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
| Simple scoring penalties | Easy to follow by hand and to change | Not calibrated, so scores are not probabilities |
| In-memory knowledge base | No database to set up; entries can come from the settings file | Does not scale to large document collections |
| Separate diagnosis per entity and time | Unrelated faults stay apart | Links between entities are missed unless you use `--combine` |
| Operator makes the final decision | Safer, and builds trust | No automatic repair |

## Limitations

- It can only find the causes listed under [Diagnostic Checks](#diagnostic-checks).
- The built-in knowledge base is a small sample. It does not search 3GPP
  specifications, vendor manuals or past incidents.
- Knowledge base entries explain a cause but do not affect its score.
- Alarm text, log messages and ticket notes are stored but not analyzed. Only the
  numeric and true/false fields listed under Diagnostic Checks are used.
- It reads files, not a continuous feed.
- It does not detect by itself that events in different cells are related.
- Its accuracy has not been measured on real or benchmark data.

## Technical Debt

**Open**

| Issue | Effect |
|---|---|
| `configs/llm/default.yaml` is not read by any code | It can drift from what an LLM integration will need |
| Tests use made-up and sample data only | Real data may reveal other problems |

**Recently fixed**

| Issue | Fix |
|---|---|
| A record could have only one layer, so correct causes could stay unverified | `layer` also accepts a list |
| Different cells and times were diagnosed together | Separate diagnosis for each entity and time window |
| Unknown record types were treated as KPIs | Marked as unknown and logged |
| Scoring penalties were fixed in the code | Set in the settings file or in Python |
| PyYAML was installed but not used | Now reads the settings file |
| Dependencies were listed twice | `requirements.txt` now points to `pyproject.toml` |
| CI had no linting or type checks | Ruff and mypy run on every change |
| Mixed timestamps and numbers stored as text stopped the run | Converted automatically |
| Missing or invalid files caused a long error trace | Short error message |

## Future Improvements

The [work items](#work-items) marked as not done are the main candidates. In rough
order:

1. Measure accuracy on TeleLogs and TelecomTS
2. Connect an LLM through the existing prompts, keeping validation in place
3. Replace the sample knowledge base with search over specifications and past incidents
4. Use digital tilt and antenna height in the downtilt check
5. Detect related events across cells, and cover core and transport faults in more depth
6. Learn from operator feedback, and test hypotheses with simulators or network tools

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
│   ├── pipeline.yaml             # Pipeline settings with their default values
│   └── llm/default.yaml          # Example LLM configuration (not loaded)
├── docs/
│   ├── architecture.md           # Module-level architecture
│   ├── rca-workflow.md           # End-to-end runtime workflow
│   └── paper/
│       ├── AI-ML-or-LLM-RCA.md   # Paper notes & this project's design
│       ├── AI-ML-or-LLM-RCA.pdf  # Source paper (primary reference)
│       └── figures/              # Figures from the paper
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
│           ├── config.py         # Reads the settings file
│           ├── pipeline.py       # run_pipeline() and run_incidents()
│           └── cli.py            # rca-pipeline command
└── tests/
    ├── fixtures/                 # Sample evidence data
    ├── test_ingestion.py         # Data ingestion
    ├── test_correlation.py       # Correlation across evidence
    ├── test_reasoning.py         # Root cause reasoning
    ├── test_validation.py        # Evidence-grounded verification
    ├── test_multi_layer.py       # Records that cover several network layers
    ├── test_paper_alignment.py   # Decision path, PCI rule, M7 and evidence blocks
    ├── test_training_and_evaluation.py  # Training examples and metrics
    ├── test_incidents_and_config.py  # Separate incidents, settings, JSON and errors
    ├── test_messy_input.py       # Mixed timestamps and badly formatted values
    ├── test_cli.py               # Command-line interface
    └── test_pipeline.py          # End-to-end smoke test
```

## Development

```bash
pip install -e ".[dev]"

pytest          # Run the tests
ruff check .    # Check style and likely bugs
mypy            # Check types
```

The [CI workflow](.github/workflows/ci.yml) runs these checks for every pull request and
every push to `main`, with the tests on Python 3.12, 3.13, 3.14 and 3.15. It also builds
the package and both Docker images.

## Documentation

- [Architecture](docs/architecture.md): how each module works
- [RCA workflow](docs/rca-workflow.md): the nine-stage workflow and how it maps to the code
- [Paper notes](docs/paper/AI-ML-or-LLM-RCA.md): a detailed account of the paper, plus this project's own design notes
- [Paper (PDF)](docs/paper/AI-ML-or-LLM-RCA.pdf): the original source, also on [arXiv](https://arxiv.org/abs/2609.02805)

## Contributing

Bug reports and pull requests are welcome. Please run `pytest`, `ruff check .` and `mypy`
before opening a pull request, and add tests for any change in behavior. The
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
