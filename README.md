<h1 align="center">LLM-Enabled Root Cause Analysis for RAN</h1>

<p align="center"><a href="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml"><img src="https://github.com/rajibdash/LLM-enabled-RCA-for-RAN/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a> <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue?logo=python&amp;logoColor=white" alt="Python 3.12+"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-blue" alt="License: GPL v3"></a> <a href="docs/paper/AI-ML-or-LLM-RCA.pdf"><img src="https://img.shields.io/badge/paper-IEEE%20WCM-00629B?logo=ieee" alt="Paper: IEEE WCM"></a></p>

Structured, evidence-grounded root cause analysis (RCA) for 5G radio access
networks (RAN). 6G is [not covered yet](#5g-and-6g-coverage). This is a reference implementation inspired by the paper *"Large
Language Models (LLMs) for Telecom Root Cause Analysis (RCA): A Structured
Reasoning Framework for Evidence-Grounded Diagnosis"* (accepted by IEEE Wireless
Communications Magazine).

> **Core message:** LLMs are valuable for telecom RCA only when embedded in a
> structured, evidence-grounded reasoning pipeline, not as a free-form chatbot.

## Contents

- **About**
  - [How the Project Began](#how-the-project-began)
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
    - [The Paper's Conclusion](#the-papers-conclusion)
  - [From the Paper to the Code](#from-the-paper-to-the-code)
  - [How It Works](#how-it-works)
    - [Worked Example](#worked-example)
- **Using it**
  - [Quick Start](#quick-start)
  - [Usage](#usage)
  - [Input Format](#input-format)
    - [Importing Vendor Files](#importing-vendor-files)
    - [Imperfect Data](#imperfect-data)
  - [Diagnostic Checks](#diagnostic-checks)
    - [Overloaded Cell (R7)](#overloaded-cell-r7)
    - [4G Anchor Cell (R54 to R57)](#4g-anchor-cell-r54-to-r57)
    - [More About the Checks](#more-about-the-checks)
    - [5G and 6G Coverage](#5g-and-6g-coverage)
  - [Causes of Throughput Drop](#causes-of-throughput-drop)
    - [Standard Alarms](#standard-alarms)
  - [Understanding the Output](#understanding-the-output)
    - [Short Faults](#short-faults)
    - [Sudden Changes](#sudden-changes)
    - [Common Questions](#common-questions)
  - [Using a Language Model](#using-a-language-model)
    - [Checking the Model's Reason](#checking-the-models-reason)
    - [Trials with Small Models](#trials-with-small-models)
    - [Searching Text by Meaning](#searching-text-by-meaning)
  - [Measuring Accuracy](#measuring-accuracy)
    - [TeleLogs Benchmark](#telelogs-benchmark)
    - [First Run on Real Measurements](#first-run-on-real-measurements)
    - [Artificial Faults](#artificial-faults)
    - [Commercial 5G Network](#commercial-5g-network)
  - [Training a Model](#training-a-model)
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
  - [Conclusion](#conclusion)
- **Reference**
  - [Repository Structure](#repository-structure)
  - [Development](#development)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [Disclaimer](#disclaimer)
  - [Authors and Credits](#authors-and-credits)
  - [License](#license)

## How the Project Began

The project started on 4 September 2026 with one document: notes on a newly published
paper about using large language models (LLMs) to find the causes of telecom faults. The
paper argues that a model is only useful for this if its reasoning follows the evidence
step by step. This repository grew from those notes into working code that applies the
idea.

| Date | Milestone |
|---|---|
| 4 Sep 2026 | Repository created, with the paper and first notes |
| 1 Oct 2026 | First working pipeline: ingestion, correlation, reasoning and validation, with tests |
| Oct 2026 | README and paper notes revised |
| 25 Dec 2026 | Rebuilt as the `ran_rca` package, with CI, Docker images, all of the paper's figures and the paper's decision path |
| 25 Dec 2026 | Several layers per record, optional language model, document search and accuracy measurement |
| 25 Dec 2026 | Live feeds, a list of 61 causes of throughput drop, and 45 more checks (R1 to R45) |
| 27 Dec 2026 | Connections between cells worked out from ordinary records, five more checks (R46 to R50), and a test of small language models on free-text tickets |
| 27 Dec 2026 | Import of CSV and 3GPP files, a [first run on real measurements](#first-run-on-real-measurements) and on [artificial faults](#artificial-faults), a better congestion check, and detection of [sudden changes](#sudden-changes) |
| 27 Dec 2026 | [Standard alarms](#standard-alarms) of O-RAN WG4 and 3GPP with three more checks (R51 to R53), short faults in long recordings, and warnings about likely mistakes in the data |
| 27 Dec 2026 | Optional [search of tickets by meaning](#searching-text-by-meaning), a comparison with [a commercial 5G network](#commercial-5g-network), and [code to train a model](#training-a-model) as in the paper |
| 27 Dec 2026 | Four checks for the [4G anchor cell](#4g-anchor-cell-r54-to-r57) (R54 to R57), and an overview of the [5G and 6G coverage](#5g-and-6g-coverage) |
| 27 Dec 2026 | The optional language model is asked in [two steps](#using-a-language-model), and its [reason is compared with the data](#checking-the-models-reason) |

The rest of this page follows the same order: the idea, the paper behind it, how the code
applies it, how to use it, what it cannot do yet, and a [conclusion](#conclusion).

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
| What goes in? | Network records in JSON, from a file or another program |
| What happens? | The records are cleaned, combined, tested against known fault patterns and scored |
| What comes out? | A ranked list of likely causes, each with its checks, evidence and a score |
| Does it use an LLM? | Only if you connect one. By default it uses fixed rules |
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
| Block error rate (BLER) | Share of data blocks that arrive damaged and must be sent again |
| MIMO rank | Number of data streams sent to a phone at the same time |
| VSWR | Shows how much transmit power is reflected in the antenna line. 1.0 is ideal; high values suggest damage |
| Radio link failure | The phone loses the radio connection and has to set it up again |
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
prototyping. The rule-based pipeline is complete and tested. A language model can be
connected, and a first small trial with a real model worked. A
[first run on real measurements](#first-run-on-real-measurements) from a 5G testbed showed clear
weaknesses: congestion and jamming were not recognized. In a
[commercial 5G network](#commercial-5g-network), most checks fired about as often in fast minutes as in
slow ones. **It is not ready for production use.**

### Work Items

Last updated: 27 December 2026.

✅ Done · 🟡 Partly done · ❌ Not done · ➖ Not planned

"Done" means built, documented and covered by automated tests, mostly with made-up data. It does
not mean proven on a real network.

**Overview:** 31 done, 6 partly done, 5 not done, 1 not planned.

**Pipeline**

| Work item | Status | Notes |
|---|---|---|
| Ingestion with cleaning of messy data | ✅ Done | Mixed timestamps, numbers as text, unknown types and layers |
| Correlation by entity and time | ✅ Done | Each cell and time window gets its own diagnosis |
| Diagnostic checks M1 to M8 | ✅ Done | M8 is this project's own definition |
| Added checks R1 to R57 | ✅ Done | Not from the paper. Each needs its own [data source](#causes-of-throughput-drop) |
| [4G anchor cell](#4g-anchor-cell-r54-to-r57) of non-standalone 5G | ✅ Done | Checks R54 to R57. Only tested with made-up cases |
| [Causes of throughput drop](#causes-of-throughput-drop) | ✅ Done | All 67 listed causes have a check, but some need data that is rarely collected |
| Detection of [sudden changes](#sudden-changes) | ✅ Done | Compares a cell with its own earlier values. Reports that something happened, not why |
| [Standard alarms](#standard-alarms) of O-RAN WG4 and 3GPP | ✅ Done | All 41 common O-RAN radio unit alarms and 205 3GPP probable causes. Vendor-specific alarms are not included |
| Warnings about likely mistakes in the data | ✅ Done | Unknown field names and [values with a suspicious unit](#imperfect-data) |
| Limits tuned to a real network | 🟡 Partly done | Four limits were compared with [a commercial 5G network](#commercial-5g-network). That data gave no reliable reason to change them. The others need an operator's counters |
| The paper's ordered decision path | ✅ Done | Optional, with `--ordered` |
| Validation and scoring | ✅ Done | Related checks support each other; penalties can be changed |
| Settings file | ✅ Done | Thresholds, scoring, time window and knowledge |
| Text and JSON reports | ✅ Done | |
| Knowledge base | ✅ Done | 64 built-in entries, your own, and keyword search over a folder of text files. No specifications are included |
| Downtilt check (M3) | ✅ Done | Uses mechanical and digital tilt, antenna height, user distance and, if supplied, beam width |
| Links between connected cells | ✅ Done | Worked out from [shared sites, shared links and neighbor lists](#input-format), or supplied by you |
| Analysis of alarm, log and ticket text | 🟡 Partly done | Finds known English phrases, denials and [phrases you add](#diagnostic-checks). An optional [search by meaning](#searching-text-by-meaning) found about a third of the causes in unseen made-up tickets, and was seldom wrong. Real tickets have not been tried |
| Live data feeds | ✅ Done | `--follow` reads a continuous stream |
| Import from vendor systems | ✅ Done | [CSV tables and 3GPP XML files](#importing-vendor-files), with a mapping file for the counter names. Not tried with a real vendor export |

**LLM and the paper's experiments**

| Work item | Status | Notes |
|---|---|---|
| Prompts with the paper's evidence blocks | ✅ Done | Used when a language model is connected |
| Training examples in the paper's format | ✅ Done | Prepares data only |
| Evaluation measures and significance tests | ✅ Done | |
| LLM connected to the pipeline | ✅ Done | Tried with Qwen2.5 1.5B on [46 made-up cases](#trials-with-small-models) |
| Accuracy measurement on labeled cases | ✅ Done | `rca-evaluate`, with 67 made-up cases |
| Accuracy on real, solved incidents | ❌ Not done | Needs cases with a confirmed cause, and healthy cells. A search in December 2026 found no public dataset of this kind |
| Step-by-step questions to the model | ✅ Done | [Two questions](#using-a-language-model), as in the paper's two-step explanation |
| Checking the model's reason against the data | ✅ Done | [Values, numbers and named faults](#checking-the-models-reason). It cannot tell whether the conclusion is right |
| Solved incidents and examples for the model | ❌ Not done | It gets knowledge entries and your documents, but no similar past cases |
| Recommended actions in the report | ❌ Not done | The paper's Fig. 1 shows them as output of an LLM. Here the report names causes only |
| Learning from corrected diagnoses | ❌ Not done | Planned as the last stage of the [workflow](docs/rca-workflow.md) |
| Larger language model | ❌ Not done | Only small models were tried, because larger ones need better hardware |
| SEKA-FT model training | 🟡 Partly done | The [training code](#training-a-model) runs, but a small trial on simulated cases gave no useful model. The paper's model needs TeleLogs and a GPU |
| Evaluation on TeleLogs | 🟡 Partly done | The [converter](#telelogs-benchmark) is written, but nothing has been measured. [Access](https://huggingface.co/datasets/netop/TeleLogs) must be requested with personal details |
| Evaluation on TelecomTS | ✅ Done | The checks ran on its [real measurements](#first-run-on-real-measurements) and [artificial faults](#artificial-faults), with poor results. Its questions for language models were not used |
| Baselines from the paper | 🟡 Partly done | [Code](#training-a-model) for all of them. The paper's comparison needs the same data and models |
| Agents, tool use and RLVR | ➖ Not planned | Not part of SEKA-FT. An agent needs tools to call, such as a network simulator, and here all checks run at once anyway |

**Project**

| Work item | Status | Notes |
|---|---|---|
| Automated tests | ✅ Done | 653 tests, on Python 3.12 to 3.15 under Linux, and on 3.12 under macOS and Windows |
| Linting and type checks | ✅ Done | Run in CI |
| Python package build | ✅ Done | Built and installed in CI |
| Docker images | ✅ Done | Built and run in CI |
| Paper summary with all figures | ✅ Done | |
| Publishing to PyPI or a container registry | 🟡 Partly done | Workflows for the [Docker image](.github/workflows/release.yml) and [PyPI](.github/workflows/pypi.yml) are [ready](#building-the-package) but have never run. Nothing has been published yet, and PyPI needs an account |

**Next steps, in order**

| Priority | Step | What it needs |
|---|---|---|
| 1 | Measure accuracy and false alarms on real incidents | 20 to 30 solved cases for a first impression, plus healthy cells |
| 2 | Tune the limits and remove checks that mislead | The results of step 1 |
| 3 | Measure the checks on TeleLogs with the [converter](#telelogs-benchmark) | Access to the dataset |
| 4 | Compare the rules with larger language models | The data of steps 1 and 3 |
| 5 | Train the paper's model with the [training code](#training-a-model) and compare the baselines | TeleLogs and a GPU |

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

### The Paper's Conclusion

The authors conclude that telecom RCA works better when the model's reasoning is tied to
network evidence and a clear decision path. On both datasets, SEKA-FT improved accuracy
and consistency over ordinary fine-tuning and prompting. For them, this shows that how the
reasoning is structured matters for reliable LLM-based RCA in future networks.

## From the Paper to the Code

This repository applies the paper's ideas mainly as ordinary code. Training a model is optional:

| Paper idea | Counterpart here |
|---|---|
| Canonical context | `Evidence` records, and the paper's evidence blocks in the prompt builder |
| True/false diagnostic checks | Eight checks for M1 to M8 in the reasoning engine, with an optional ordered mode |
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
| Prompting a language model | Included, optional | [`llm`](src/ran_rca/llm/); a general connection, not the paper's trained model |
| Training settings | Included | Defaults of [`finetune.py`](src/ran_rca/training/finetune.py); the paper leaves some open |
| Downtilt refinement (M3) | Simplified | Uses tilt, height and distance; the paper gives no limits, so the rule is this project's own |
| Knowledge grounding | Simplified | Small built-in knowledge base and keyword search over your own files |
| M8 | Own definition | The paper counts an eighth candidate but does not describe it; here it means a transport bottleneck. The TeleLogs paper lists overlapping coverage from other sites as its remaining cause, which is R25 here |
| Fine-tuning and baselines | Code included | [Training a Model](#training-a-model); tried at small scale only |
| The fine-tuned model and reported scores | Not included | Need the datasets and a GPU |
| Agents, tool use, RLVR and image input | Not included | Reviewed in the paper, but not part of SEKA-FT |

Confidence scores and the validation stage are this project's own additions.

## How It Works

```mermaid
flowchart LR
    T[Raw telemetry] --> I[Ingestion]
    I --> C[Correlation]
    C --> R[Reasoning]
    K[Knowledge base] --> R
    M[Language model, optional] -.-> R
    R --> V[Validation]
    V --> O[Ranked diagnosis]
    O --> H[Operator review]
```

| Stage | Module | What it does |
|---|---|---|
| Ingestion | [`ingestion`](src/ran_rca/ingestion/) | Converts each record into a common `Evidence` object with a type, network layer, entity and timestamp. Unusable records are skipped and logged. |
| Correlation | [`correlation`](src/ran_rca/correlation/) | Separates evidence by network entity and time, starting a new incident after a gap of more than 15 minutes. Settings such as antenna tilt carry over to later incidents. Incidents of connected entities refer to each other. |
| Retrieval | [`retrieval`](src/ran_rca/retrieval/) | Looks up supporting domain knowledge for each candidate in a small built-in knowledge base covering downtilt, handover, scheduling, interference and transport, and in your own documents if you supply a folder. |
| Reasoning | [`reasoning`](src/ran_rca/reasoning/) | Runs up to 65 yes/no checks on the evidence and creates one candidate cause for each check that fires. Causes only mentioned in text are added with a low score. After validation, it ranks the candidates by score. |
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
Checks that fired: downtilt_check
Checks that did not fire: speed_check, low_rb_check, handover_check, distance_check, interference_check, sinr_check, coverage_check, low_tilt_check, pci_confusion_check, overlap_check, blocked_path_check
Checks without data: neighbor_check, transport_check

#1 (score=1.000)
Root cause candidate M3: Aggressive serving-cell downtilt causes edge coverage loss
Found by: downtilt_check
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
| `--mapping FILE` | Read a [CSV or 3GPP XML export](#importing-vendor-files) |
| `--config FILE` | Use a settings file, such as [`pipeline.yaml`](configs/pipeline.yaml) |
| `--knowledge FOLDER` | Search your own `.md` and `.txt` files, such as site guides or past incident reports, and list the matching passages for each cause |
| `--llm-config FILE` | Also ask a [language model](#using-a-language-model) |
| `--text-config FILE` | Also [search tickets and logs by meaning](#searching-text-by-meaning) |
| `--follow` | Keep reading records from standard input and report changes |
| `--json` | Print the result as JSON for use in other tools |

Use `-` as the file name to read from another program:

```bash
cat evidence.jsonl | rca-pipeline -
```

**Continuous feed**

With `--follow`, the command keeps running and reads one JSON record per line:

```bash
tail -F live-records.jsonl | rca-pipeline - --follow
```

- Each entity is diagnosed on its latest 15 minutes of records, plus its settings such as
  antenna tilt. Change this with `time_window_minutes` in the settings file.
- A report appears only when the causes change or a new [sudden change](#sudden-changes) is seen. When a fault is gone, one report with `M0`
  says so.
- New records are diagnosed after one second without input, and at least every five seconds
  while records keep arriving.
- Records older than the time window are ignored, and faulty lines are skipped. Both are
  logged.
- With `--json`, each report is one line. Stop with Ctrl+C.
- `--combine` and `--llm-config` cannot be used with it.

Any source works if its records arrive as JSON Lines, such as the output of a Kafka or
MQTT command-line client.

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

The input is a JSON list of records, an object with a `records` list, or JSON Lines with
one record per line. See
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
- Incidents of connected entities at about the same time are listed as related, with the
  reason. They are still diagnosed separately. Entities count as connected if:
  - one names the other in `connected_to`, such as `"connected_to": ["link-7"]`
  - both name the same third entity in `connected_to`, such as a shared link
  - they have the same `site_id` or `serving_gnodeb_id`
  - the `serving_pci` of one is in the `neighbor_pcis` of the other. PCIs are reused across
    a network, so a PCI that several entities in the data use is ignored. If your data
    covers distant regions, a match can still be wrong
- If records from different entities belong together, such as a cell and the transport
  link behind it, use `--combine` to diagnose them as one incident.

The diagnostic checks read these attributes. All are optional, and a check with no
data does not fire:

| Attribute | Unit | Used for |
|---|---|---|
| `scheduled_rbs` | Resource blocks | M1 |
| `carrier_rbs` | Resource blocks of the whole carrier, such as 273 for 100 MHz or 106 for 40 MHz at 30 kHz subcarrier spacing | M1, for narrow carriers |
| `handover_count` | Count | M2 |
| `mechanical_downtilt_deg`, `digital_tilt_deg` | Degrees | M3, added together. Values above 90, such as 255 for "default", are ignored |
| `ue_speed_kmh` | km/h | M4 |
| `serving_pci`, `neighbor_pcis` | Number, list of numbers | M5 |
| `pci_mod_collision` | `true` or `false` | M5, if the PCIs are not available |
| `antenna_height_m`, `vertical_beamwidth_deg` | m, degrees | M3, together with `ue_distance_km` |
| `ue_distance_km` | km | M6, M3 |
| `ue_bearing_deg` | Degrees from north, seen from the site to the user | R21 |
| `downlink_throughput_mbps` | Mbps | Symptom line, M7 |
| `neighbor_throughput_mbps` | Mbps | M7 |
| `serving_ss_sinr_db` | dB | R1, R13 |
| `dl_bler_pct` | Percent, 0 to 100 | R2 |
| `mimo_rank` | Number of layers | R3 |
| `vswr` | Ratio, 1 or more | R4 |
| `rlf_count` | Count | R5 |
| `serving_ss_rsrp_dbm` | dBm | R6 |
| `prb_utilization_pct`, `pdcch_utilization_pct` | Percent | R7, R8 |
| `active_users`, `usual_active_users` | Average number of users with data to send | R7 |
| `usual_downlink_throughput_mbps` | Mbps for each user | R7 |
| `ul_interference_dbm` | dBm per resource block | R9 |
| `sync_lost` | `true` or `false` | R10 |
| `handover_failure_pct` | Percent | R11 |
| `missing_neighbor_count` | Count | R12 |
| `dl_mcs` | Modulation index, 0 to 31 | R13 |
| `active_carriers`, `expected_carriers` | Count | R14 |
| `branch_rssi_dbm` | List of dBm values, one per antenna branch | R15 |
| `cell_traffic_gb`, `usual_cell_traffic_gb` | GB, for the same length of time | R16 |
| `energy_saving_active` | `true` or `false` | R17 |
| `planned_` and a setting's name | As the setting | R18 |
| `backhaul_packet_loss_pct`, `backhaul_utilization_pct` | Percent | R19 |
| `site_id`, `serving_gnodeb_id` | Name or number | Links between cells of one site |
| `ul_interference_by_symbol_dbm` | List of dBm values, one per uplink symbol in time order, at least 6 | R49, R50 |
| `oran_fault_id`, `probable_cause`, `alarm_severity`, `alarm_cleared`, `alarm_source` | See [Standard Alarms](#standard-alarms) | R4, R7, R10, R28, R33 to R36, R39, R51 to R53 |
| `deployment_mode` | `NSA` or `SA` | R31, R54 to R57, which do not apply to standalone 5G |
| `anchor_rsrp_dbm`, `anchor_sinr_db` | dBm, dB, measured on the 4G cell | R54 |
| `anchor_prb_utilization_pct` | Percent of the 4G cell | R55 |
| `nr_addition_failure_pct` | Percent of the attempts to add 5G | R56 |
| `nr_leg_failure_count` | Count of unexpected losses of the 5G part | R56 |
| `anchor_handover_count`, `anchor_rlf_count` | Count, on the 4G side | R57 |
| Other fields for R20 to R50 | The unit is at the end of each name | See [Diagnostic Checks](#diagnostic-checks) |

For M5 and M7, put the serving and neighbor values in the same record. Other
attributes, such as azimuth, are stored but only compared with a planned value, if there is one.

### Importing Vendor Files

`--mapping` reads files that other systems export, without converting them first:

```bash
rca-pipeline export.csv --mapping my-mapping.yaml
```

| File | Read as |
|---|---|
| `.xml`, `.xml.gz` | 3GPP measurement file, as defined in TS 32.435. Values marked as suspect are skipped, and counters of one cell and period are joined |
| Anything else, also with `.gz` | Table with a header line, such as CSV |

Every vendor names its counters differently, so the mapping file says which column fills
which field. It can also change units and work out rates:

```yaml
entity_column: Cell Name
timestamp_column: Time
timezone: Europe/Berlin
layer: [physical, mac]
fields:
  prb_utilization_pct: DL PRB Usage
  dl_bler_pct: {column: DL BLER, scale: 100}
  handover_failure_pct: {column: HO Failures, divide_by: HO Attempts, scale: 100}
```

Start from one of these files:

- [csv-example.yaml](configs/import/csv-example.yaml) shows every setting for tables.
- [3gpp-example.yaml](configs/import/3gpp-example.yaml) uses counter names from TS 28.552. Your
  equipment may use others.
- [telecomts.yaml](configs/import/telecomts.yaml) reads a public dataset.

A column that is missing in the file is logged. A misspelled field name of this
project causes a [warning](#imperfect-data).

### Imperfect Data

- Records without a required field, or with an invalid timestamp, are skipped with a
  logged warning.
- Times without a time zone are assumed to be UTC, and all times are converted to
  UTC. Different timestamp styles can be mixed in one file.
- Numbers stored as text, such as `"90"`, are converted. Values that are not numbers,
  such as `"n/a"`, are ignored with a logged warning.
- A decimal comma is understood, as in `"99,5"`. `"1,234"` is ignored with a warning, because it
  could also mean 1234.
- Spaces around entity names are removed. Names that differ only in case, such as `Cell-1` and
  `cell-1`, stay separate and are logged, except in a live feed.
- An unrecognized `type` or `layer` is kept as `unknown` and logged.
- A field name that no check uses is logged once, with a suggestion if it looks misspelled.
- A value outside the believable range, such as a positive RSRP, is logged once. So is a load
  that never exceeds 1, because it may be a fraction instead of a percentage. The values are
  still used as they are.

## Diagnostic Checks

Each check asks one question a RAN engineer would ask while troubleshooting. Codes
M1 to M7 follow the paper's example case. The
explanations in the "why" column are general radio knowledge, not statements from the
paper. The paper gives limits for M1, M4 and M6; it
gives none for handovers or downtilt, so those are this project's own, as is all of
M8 and R1 to R57. By default every check runs; use `--ordered` for the
paper's order.

| Code | Root cause | Fires when | Why it slows users down | Layer |
|---|---|---|---|---|
| M1 | Insufficient scheduled resource blocks | Average `scheduled_rbs` is below 160, or below 59% of `carrier_rbs` if that is less | The UE gets too little radio capacity, for example during congestion | MAC/RLC |
| M2 | Frequent handovers | `handover_count` is 3 or more | Each cell change can briefly interrupt data | RRC |
| M3 | Aggressive serving-cell downtilt | `mechanical_downtilt_deg` plus `digital_tilt_deg` is above 20, unless the user is known to be within or below the beam | The signal is weak at the cell edge | Physical |
| M4 | Excessive UE speed | `ue_speed_kmh` is above 40 | Fast movement makes the radio link less stable | MAC/RLC |
| M5 | PCI collision interference | A neighbor has the same PCI mod 30, or `pci_mod_collision` is `true` | A neighbor cell interferes with the serving cell | Physical |
| M6 | Serving-cell coverage overshoot | `ue_distance_km` is above 1.0 | The UE is served by a cell that is too far away | Physical |
| M7 | Faster neighboring cell | `neighbor_throughput_mbps` is above `downlink_throughput_mbps` | The UE is not on the best available cell | Physical |
| M8 | Transport-layer bottleneck | Transport evidence appears alongside another layer | The radio link may be fine, but traffic is held up behind it | Transport |
| R1 | Low SINR | Average `serving_ss_sinr_db` is below 0 | The signal is weak compared with interference and noise, so data must be sent slowly | Physical |
| R2 | High block error rate | Average `dl_bler_pct` is above 20, leaving out records with `prb_utilization_pct` below 1 | Failed blocks are sent again, which uses up capacity | MAC/RLC |
| R3 | Low MIMO rank | Average `mimo_rank` is below 1.5 | Fewer data streams are sent in parallel | Physical |
| R4 | High VSWR | `vswr` is above 1.5 | Power is reflected by a damaged cable, connector or antenna | Physical |
| R5 | Radio link failures | `rlf_count` is 3 or more | The phone must connect again each time | RRC |
| R6 | Weak coverage | Average `serving_ss_rsrp_dbm` is below -110 | The signal is too weak for fast transmission | Physical |
| R7 | Overloaded cell | Average `prb_utilization_pct` is above 90 with 2 or more `active_users`, or [many users are slow](#overloaded-cell-r7) | Many users share the capacity | MAC/RLC |
| R8 | Control channel shortage | Average `pdcch_utilization_pct` is above 90 | Users cannot be scheduled in time | MAC/RLC |
| R9 | High uplink interference | Average `ul_interference_dbm` is above -105 | Replies and confirmations from the phone get lost | Physical |
| R10 | Lost time synchronization | `sync_lost` is `true` | Cells send and receive at the wrong moment and disturb each other | Physical |
| R11 | Failed handovers | Average `handover_failure_pct` is above 5 | The connection breaks when changing cell | RRC |
| R12 | Missing neighbor relations | `missing_neighbor_count` is 1 or more | The phone cannot move to the better cell | RRC |
| R13 | Low modulation despite a good signal | Average `dl_mcs` is below 10 while average `serving_ss_sinr_db` is 15 or more | Data is sent more slowly than the signal allows | MAC/RLC |
| R14 | Missing carriers | Average `active_carriers` is below `expected_carriers` | Part of the bandwidth is not used | RRC |
| R15 | Unequal antenna branches | Values in `branch_rssi_dbm` differ by more than 6 dB | A broken branch reduces signal and data streams | Physical |
| R16 | Traffic almost stopped | `cell_traffic_gb` is below 10% of `usual_cell_traffic_gb` | The cell may be "sleeping": it looks healthy but serves no one | Any |
| R17 | Energy saving active | `energy_saving_active` is `true` | Carriers or antennas may be switched off | Any |
| R18 | Settings differ from the plan | A setting differs from its planned value | A change or mistake may have reduced performance | Any |
| R19 | Backhaul congestion or loss | Average `backhaul_packet_loss_pct` is above 1, or average `backhaul_utilization_pct` is above 90 | Data is held up or lost behind the radio site | Transport |
| R20 | Too little downtilt | `mechanical_downtilt_deg` plus `digital_tilt_deg` is below 2, both known | The cell reaches too far and disturbs others | Physical |
| R21 | Swapped sectors | Users (`ue_bearing_deg`) are on average more than 90° away from `mechanical_azimuth_deg` | Users are served from behind the antenna | Physical |
| R22 | Uplink weaker than downlink | `ul_sinr_db` is more than 15 below `serving_ss_sinr_db` | Confirmations from the phone get lost | Physical |
| R23 | Beam failures | `beam_failure_count` is 3 or more | The phone must find a new beam each time | Physical |
| R24 | PCI confusion | A PCI appears twice in `neighbor_pcis` | Handovers can go to the wrong cell | Physical |
| R25 | Overlapping coverage | On average 3 or more values in `neighbor_rsrp_dbm` come within 6 dB of `serving_ss_rsrp_dbm` | No cell is clearly the strongest, so they disturb each other | Physical |
| R26 | Uplink control or access channel shortage | `pucch_utilization_pct` is above 90, or `prach_failure_pct` is above 10 | Phones wait for access or cannot confirm data | MAC/RLC |
| R27 | Scheduler, QoS or slice limit | `downlink_throughput_mbps` is at least 95% of `rate_limit_mbps` | The network caps the speed | MAC/RLC |
| R28 | Baseband or license limit | `baseband_load_pct` is above 90, or `license_usage_pct` is above 95 | The site cannot handle more traffic | Any |
| R29 | Wrong or late quality reports | `cqi_age_ms` is above 160, or `cqi` is below 7 while the SINR is 15 or more | The cell chooses the wrong data rate | MAC/RLC |
| R30 | RLC retransmissions | `rlc_retransmission_pct` is above 2 | Data is sent again with a long delay | MAC/RLC |
| R31 | Poor 4G/5G split | `nr_traffic_share_pct` is below 50 while the SINR is 15 or more. Not for standalone 5G | The faster 5G link is hardly used | RRC |
| R32 | Poor load balancing | `prb_utilization_pct` is more than 40 above `neighbor_prb_utilization_pct` | Users stay on the busy cell | RRC |
| R33 | Hardware fault | `hardware_alarm` is `true` | Faulty equipment transmits less or not at all | Any |
| R34 | Overheating | `unit_temperature_c` is above 85 | Hot equipment lowers its power | Any |
| R35 | Power supply problem | `on_battery` is `true`, or `supply_voltage_v` is below 43 | The site may switch off carriers | Any |
| R36 | Software fault or failed upgrade | `software_crashed` is `true`, throughput is over 20% below `throughput_before_upgrade_mbps`, or an alarm reports faulty software, files or settings | Restarts or bugs reduce performance | Any |
| R37 | Optimization functions in conflict | `son_change_count` is 5 or more | Settings never become stable | Any |
| R38 | Backhaul delay or jitter | `backhaul_delay_ms` is above 20, or `backhaul_jitter_ms` is above 5 | TCP slows down | Transport |
| R39 | Fronthaul problem | `fronthaul_error_count` is 10 or more, or `fronthaul_utilization_pct` is above 90 | Radio data is lost inside the site | Transport |
| R40 | Wrong MTU or QoS marking | `path_mtu_bytes` is below `required_mtu_bytes`, or `dscp` differs from `expected_dscp` | Packets are split, dropped or delayed | Transport |
| R41 | Microwave fading | `microwave_rx_dbm` is more than 10 below `microwave_normal_rx_dbm` | The link must use a slower rate | Transport |
| R42 | Core overload | `core_load_pct` is above 90 | Traffic waits in the core network | Core |
| R43 | Subscription limit | `downlink_throughput_mbps` is at least 95% of `subscription_limit_mbps` | The user gets the speed that was paid for | Any |
| R44 | Slow server or TCP problems | `server_delay_ms` is above 200, or `tcp_retransmission_pct` is above 2 | The problem is outside the mobile network | Service |
| R45 | Phone limits | `ue_throttled` is `true`, or throughput is at least 95% of `ue_max_throughput_mbps` | The phone cannot go faster | Any |
| R46 | Blocked signal path | Average `serving_ss_rsrp_dbm` is below -110 although `ue_distance_km` is at most 0.3 | A building or trees weaken the signal | Physical |
| R47 | Busy neighbor cells | Average `serving_ss_rsrp_dbm` is -95 or more, average `serving_ss_sinr_db` is below 0, and average `neighbor_prb_utilization_pct` is above 70 | Neighbors on the same frequency drown out a strong signal | Physical |
| R48 | Passive intermodulation | `ul_interference_dbm` rises and falls with `prb_utilization_pct` (correlation of 0.7 or more) and exceeds -105 | Bad connectors or rust turn the cell's own signal into interference | Physical |
| R49 | External interference | Average `ul_interference_dbm` is above -105, does not follow the load (correlation within ±0.3), and neither R10 nor R50 fires | A jammer or illegal repeater disturbs the uplink | Physical |
| R50 | Atmospheric ducting | In `ul_interference_by_symbol_dbm`, the first third is more than 6 dB above the last third, and the peak exceeds -105 | Late signals from distant cells hit the first uplink symbols | Physical |
| R51 | Radio unit locked | O-RAN alarm 24, "Unit blocked" | An operator has switched the unit off, for example for maintenance | Any |
| R52 | Faulty transmission link | A 3GPP alarm for a link, such as "Loss Of Signal" | Data is lost or the link is down. The alarm does not say which link it is | Transport |
| R53 | Harmful conditions at the site | An alarm for fire, smoke, water, ice, storm, vibration, humidity or cold | Equipment is damaged or shuts down | Any |
| R54 | Weak 4G anchor signal | Average `anchor_rsrp_dbm` is below -110, or average `anchor_sinr_db` is below 0 | 5G is kept only while the 4G connection works | Physical |
| R55 | Overloaded 4G anchor cell | Average `anchor_prb_utilization_pct` is above 90 | Control messages, and data sent over 4G, have to wait | MAC/RLC |
| R56 | 5G not added or often lost | Average `nr_addition_failure_pct` is above 5, or `nr_leg_failure_count` is 3 or more | The user falls back to 4G speed | RRC |
| R57 | Unstable 4G anchor connection | `anchor_handover_count` or `anchor_rlf_count` is 3 or more | The 5G part may be released and added again each time | RRC |

**R1 to R57 are this project's own**, with rules of thumb as limits. Tune them for your
network in the [settings file](configs/pipeline.yaml). They appear in a report only if the
value was measured, and `--ordered` leaves them out because they are not on the paper's
path.

R4, R7, R10, R28, R33 to R36 and R39 also fire on a matching [standard alarm](#standard-alarms).
R51 to R53 depend on one.

R1, R2, R3, R5, R6, R9, R11, R22, R23, R30 and R56 are often effects of another fault. For example, too much downtilt lowers
the SINR. They therefore rank below a root cause that was found and do not lower its score.
If one of them is the only finding, look for what is behind it.

**Telling interference apart (R47 to R50).** These checks look for patterns, so they need more
data than R9. R48 and R49 need at least 6 records with both load and interference, in which
the load varies by at least 20 percentage points. R49 also needs `sync_lost` and
`ul_interference_by_symbol_dbm`, because it is only concluded once the other sources are
ruled out. Without this data, only the general finding R9 appears. A pattern is a strong
hint, not proof: confirm R48 with a PIM test and R49 with a spectrum analyzer.

**Similar to a blocked path (R46).** Low transmit power and indoor users look the same in the
data. Rule them out first.

### Overloaded Cell (R7)

Resource block use alone is a poor sign of congestion: one large download can fill a cell,
and a crowded cell can stay well below 90%. R7 therefore also uses the number of active users
and the average speed of each user, `downlink_throughput_mbps`. It fires in either of these cases:

| Case | Conditions |
|---|---|
| The cell is full | Resource block use is above 90%. If `active_users` is known, it must be 2 or more |
| Many users are slow | At least 20 active users with less than 5 Mbps each |

If you supply usual values for the same cell and time of day, they replace the fixed limits of
the second case: `usual_active_users` (at least 50% more users than usual) and
`usual_downlink_throughput_mbps` (more than 30% slower than usual).

The second case does not fire if something else explains the low speed:

- resource block use is below 40%, so capacity is free and the limit is probably behind the radio
- the signal is weak (R6) or the SINR is low (R1)

All of these limits are rules of thumb. In 3GPP files, the user count is `DRB.MeanActiveUeDl` and
the speed of each user is `DRB.UEThpDl`.

### 4G Anchor Cell (R54 to R57)

There are two ways to run 5G:

| Mode | How it works | `deployment_mode` |
|---|---|---|
| Non-standalone | A 4G cell, the anchor, controls the connection, and a 5G cell is added for speed. A fault on the 4G side can therefore make 5G slow | `NSA` |
| Standalone | The phone uses 5G alone | `SA` |

- R54 to R57 look at the anchor. Their data must be measured on the **4G cell**, or while adding the 5G cell to it.
- For standalone 5G they are skipped, and so is R31, because there is no 4G part. Without a mode, they run
  whenever their data is there.
- A cell can serve both kinds of users, so give each record its mode if you can. A record without one follows the
  other records of its cell.
- Many apps report one signal value without saying whether it is from 4G or 5G. Do not put 4G values into
  `serving_ss_rsrp_dbm` or `serving_ss_sinr_db`, which are meant for 5G.
- The limits are rules of thumb, and the checks have only met made-up cases.

### More About the Checks

**Comparing with the plan (R18).** Add the planned value of any setting with `planned_` in
front of its name. The report then names each setting that differs:

```text
"channel_bandwidth_mhz": 20, "planned_channel_bandwidth_mhz": 100
```

**Layer** is where validation expects to find evidence for that cause. A cause can
fire without it, but it will score lower and will not be verified, so set the
`layer` field on your records. If one record holds data from several layers, list
them all, for example `"layer": ["physical", "mac_rlc", "rrc"]`.

**How height is used for M3.** Too much tilt weakens the signal for users above the
antenna's main beam. From the antenna height and the user's distance, the check works out
how far below the horizon the user is. If the user is within or below the beam, tilt cannot
be the reason and M3 does not fire. Without `vertical_beamwidth_deg`, the center of the
beam is used. Without height or distance, only the tilt limit applies. This assumes flat
ground and a phone 1.5 m above it.

**Causes found in text.** The `description` of a record is searched for phrases such as
"ping-pong", "PCI collision" or "backhaul congestion". If a check already fired, the
mention is added as supporting evidence. If not, the cause is listed with a score of at
most 0.1 and is never verified. Denied phrases, such as "no ping-pong" or "ping-pong was not
seen", are skipped. With `--ordered`, text does not add causes. Add your own phrases, in any
language, under `text_phrases` in the [settings file](configs/pipeline.yaml). Tickets in other words can
be [searched by meaning](#searching-text-by-meaning).

M8 only shows that transport evidence is present, not that the transport network is
faulty. Treat it as a prompt to look there. If transport data shows a fault, R19 or R38 to R41
replaces it.

If no check fires, the pipeline returns a low-confidence `M0` (undetermined)
result instead of guessing. To tune the numeric thresholds, pass a
`DiagnosticThresholds` object to
[`ReasoningEngine`](src/ran_rca/reasoning/engine.py).

### 5G and 6G Coverage

| Area | Covered? |
|---|---|
| Common 5G radio faults: coverage, interference, mobility, beams, load, hardware | Yes |
| Standard O-RAN and 3GPP alarms | Yes |
| Non-standalone 5G with a 4G anchor | Yes, with R31 and R54 to R57. A fault of the X2 link between the 4G and 5G nodes has no check of its own |
| Slice or QoS limits, energy saving | One simple check each, R27 and R17 |
| Millimeter-wave bands | Not separately. The limits are meant for lower bands and may not fit |
| Low-latency services, low-cost devices (RedCap), satellite access | No |
| O-RAN management (SMO) and RAN controllers (RIC) | No connection to them |
| **6G** | **No.** There are no finished 6G specifications yet, so checks and limits would be guesses |

## Causes of Throughput Drop

This is an overview of what can lower a cell's throughput. It is general radio network
knowledge, not taken from the paper. It covers the usual causes but cannot be complete,
because equipment and sites differ.

The project has a check for each of these 67 causes. The code shows which
[check](#diagnostic-checks) is used. An earlier version listed 61, but one of them, "transport
evidence next to a radio problem" (M8), is a prompt to look at the transport network and not a
cause, so it was removed.

> **A check is not proof that a cause can be found in practice.** Each one needs its own
> data, and ordinary cell counters do not include everything. Most checks have only been
> tested with made-up cases. In a [run on real measurements](#first-run-on-real-measurements),
> R7 missed the congestion because the data has no user counts.

| Data source | Needed for |
|---|---|
| Cell counters and drive tests | Most of M1 to M7, R1 to R16, R20 to R32, R46 to R50 and R54 to R57 |
| Planning data | R14, R18, R21 and R32 |
| Equipment alarms and site monitoring | R10, R17, R28, R33 to R37 and R51 to R53 |
| Transport monitoring | M8, R19 and R38 to R41 |
| Core, subscription, server or phone data | R27 and R42 to R45 |

R10, R17, R33, R51 to R53 and parts of R35, R36 and R45 only pass on what another system reports. They
bring the information together but do not find anything new.

**Coverage and antenna**

| Cause | Detected by |
|---|---|
| Too much downtilt | M3 |
| Overshooting cell | M6 |
| Too little downtilt | R20 |
| Coverage holes, cell edge or indoor loss | R6 |
| Blocking by buildings or trees | R46 |
| Wrong azimuth or height | R18, if the plan is supplied |
| Swapped sectors or feeders | R21 |
| Low transmit or reference signal power | R18, if the plan is supplied |
| Uplink weaker than downlink | R22 |
| Poor beam settings, beam failure or slow beam switching | R23 |

**Interference**

| Cause | Detected by |
|---|---|
| PCI collision (same PCI mod 30) | M5 |
| Other PCI conflicts or confusion | R24 |
| Neighbor cells on the same frequency under high load | R47 |
| Overlapping coverage (pilot pollution) | R25 |
| TDD cells out of sync | R10 |
| TDD cells with different uplink and downlink patterns | R18, if the plan is supplied |
| Atmospheric ducting from distant cells | R50 |
| Passive intermodulation from bad connectors or rusty metal | R48 |
| External sources, such as jammers or illegal repeaters | R49 |

**Capacity and scheduling**

| Cause | Detected by |
|---|---|
| Too few resource blocks per user | M1 |
| Too many active users | R7 |
| Shortage of downlink control channel (PDCCH) | R8 |
| Shortage of uplink control or random access channels (PUCCH, PRACH) | R26 |
| Scheduler, QoS or slice limits | R27 |
| Baseband processing or license limits | R28 |

**Link quality and MIMO**

| Cause | Detected by |
|---|---|
| Low SINR | R1 |
| High block error rate, many retransmissions | R2 |
| Low MIMO rank | R3 |
| Low modulation (MCS) or poor link adaptation | R13 |
| Wrong or late channel quality reports | R29 |
| Carrier aggregation or dual connectivity not added, or dropped | R14 |
| RLC retransmissions | R30 |
| Poor split of traffic between 4G and 5G | R31 |
| Weak or disturbed signal of the 4G anchor | R54 |
| Overloaded 4G anchor cell | R55 |
| 5G cannot be added to the 4G connection, or is lost | R56 |

**Mobility**

| Cause | Detected by |
|---|---|
| High user speed | M4 |
| Frequent or ping-pong handovers | M2 |
| Radio link failures | R5 |
| A faster neighbor cell is not used | M7 |
| Late, early or wrong-cell handovers | R11 |
| Missing neighbor relations | R12 |
| Frequent handovers or link failures of the 4G anchor | R57 |
| Poor load balancing between cells | R32 |

**Hardware and software**

| Cause | Detected by |
|---|---|
| High VSWR from damaged cables, connectors or water | R4 |
| Failed antenna branch | R15 |
| Faulty radio unit, amplifier or baseband unit | R33 |
| Overheating or fan failure | R34 |
| Power supply problems | R35 |
| Sleeping cell that raises no alarm | R16 |
| Software bug or failed upgrade | R36 |
| Fire, water, ice, storm or cold at the site | R53 |

**Configuration**

| Cause | Detected by |
|---|---|
| Wrong bandwidth, bandwidth part, numerology or TDD pattern | R18, if the plan is supplied |
| Settings changed by mistake, or different from the plan | R18 |
| Energy saving that switches off carriers or antennas | R17 |
| Automatic optimization functions working against each other | R37 |
| Radio unit locked by an operator | R51 |

**Transport**

| Cause | Detected by |
|---|---|
| Backhaul congestion or packet loss | R19 |
| Backhaul delay or jitter | R38 |
| Fronthaul errors or too little capacity | R39 |
| Wrong MTU size or QoS marking | R40 |
| Microwave link fading in rain | R41 |
| Broken or faulty transmission link | R52 |

**Outside the RAN, but similar to the user**

| Cause | Detected by |
|---|---|
| Core network overload | R42 |
| Subscription speed limit | R43 |
| Slow server or TCP problems | R44 |
| Phone limits, overheating or battery saving | R45 |

### Standard Alarms

A record can carry an alarm as defined by O-RAN or 3GPP. The report lists the alarm, and a
matching check names the cause:

| List | Source | In this project |
|---|---|---|
| Common alarms of an O-RAN radio unit (O-RU) | O-RAN WG4 management plane, Annex A, published as [ETSI TS 104 023 V17.1.0](https://www.etsi.org/deliver/etsi_TS/104000_104099/104023/17.01.00_60/ts_104023v170100p.pdf) | All 41 |
| Probable causes, for any equipment including O-DU, O-CU and gNB | [3GPP TS 28.111 V20.0.0](https://www.3gpp.org/ftp/Specs/archive/28_series/28.111/28111-k00.zip), Annex B | All 205; 115 support a cause and 90 are only listed |

**This is not every alarm that exists.** Vendors define their own, and O-RAN reserves the numbers
1000 to 65535 for them. Those are shown as "vendor-specific" and need the vendor's manual. The
WG4 list covers the radio unit only.

**What comes from where:** the numbers, names and severities are from the specifications. The link
to a check and the "where to look first" column are this project's own, from general knowledge.
They have only been tested with made-up alarms.

| Field | Meaning |
|---|---|
| `oran_fault_id` | Number of the O-RAN alarm (`fault-id`) |
| `probable_cause` | Number or English name of the 3GPP probable cause |
| `alarm_severity` | `critical`, `major`, `minor`, `warning` or `cleared` |
| `alarm_cleared` | `true` if the record reports the end of the alarm |
| `alarm_source` | The faulty part, as text |

```json
{"entity_id": "ru-1", "timestamp": "2026-01-01T10:00:00", "type": "alarm", "layer": "physical", "oran_fault_id": 18, "alarm_severity": "critical", "alarm_source": "RU"}
```

- Alarms with severity `minor` or `warning` are listed but support no cause, because the unit
  still works. So are messages that an alarm has ended.
- An alarm that began and ended during the incident still supports its cause.
- Without a severity, the alarm supports its cause unless O-RAN only allows `minor` for it.
- Several alarms can come from one fault. The report does not say which came first in the chain.

**O-RAN WG4 alarms**

| No. | Alarm | Severity | Check | Where to look first |
|---|---|---|---|---|
| 1 | Unit temperature is high | Minor, major | R34 | Blocked airflow, dirty or failed fan, strong sun, failed air conditioning |
| 2 | Unit dangerously overheating | Critical | R34 | As for high temperature. The unit switches off its carriers to protect itself |
| 3 | Ambient temperature violation | Minor | R53 | Weather outside the unit's limits, failed cooling or heating of the cabinet |
| 4 | Temperature too low | Critical, minor | R53 | Cold start, failed heater. During start-up the unit waits until it is warm |
| 5 | Cooling fan broken | Critical, major | R34 | Worn or blocked fan, loose cable, failed fan supply |
| 6 | No fan detected | Minor | R34 | Fan missing, wrong type, loose connector |
| 7 | Tuning failure | Critical | R33 | Faulty filter motor or control, frequency outside the filter's range |
| 8 | Filter unit faulty | Critical | R33 | Defective filter, water or mechanical damage |
| 9 | Transmission quality deteriorated | Major | R33 | Ageing or overdriven amplifier, failed linearization, faulty transmitter |
| 10 | RF Module overvoltage protection faulty | Minor | R33 | Protection used up by lightning or surges, bad grounding |
| 11 | Configuring failed | Critical | R36 | Setting that the unit does not support, software error, hardware fault |
| 12 | Critical file not found | Critical | R36 | Interrupted software download, damaged storage |
| 13 | File not found | Major | R36 | Incomplete software package, damaged storage |
| 14 | Configuration file corrupted | Major | R36 | Conflicting settings, interrupted update, damaged storage |
| 15 | Unit out of order | Critical | R33 | General hardware or software failure. Reset first, then replace the unit |
| 16 | Unit unidentified | Major | R33 | Damaged memory, missing product code or serial number |
| 17 | No external sync source | Major | R10 | GNSS antenna or cable, blocked sky view, PTP or SyncE lost on the fronthaul |
| 18 | Synchronization Error | Critical | R10 | Lost PTP, SyncE or GNSS for too long. The unit stops transmitting |
| 19 | TX out of order | Critical | R33 | Failed amplifier or transmitter, internal connection |
| 20 | RX out of order | Critical | R33 | Failed low-noise amplifier or receiver, internal connection |
| 21 | Increased BER detected on the optical connection | Major | R39 | Dirty or bent fiber, weak or wrong optical module |
| 22 | Post-test failed | Critical | R33 | Defective component found at power-on |
| 23 | FPGA SW update failed | Major | R36 | Interrupted or damaged download, wrong software version |
| 24 | Unit blocked | Critical | R51 | Locked by an operator, for example for maintenance, and not unlocked |
| 25 | Reset Requested | Critical | R33 | Temporary internal fault that needs a reset. Look for a pattern if it repeats |
| 26 | Power Supply Faulty | Minor, major, critical | R35 | Mains, rectifier or battery fault, loose or undersized power cable |
| 27 | Power Amplifier faulty | Major, critical | R33 | Failed amplifier, often after overheating or high reflected power |
| 28 | C/U-plane logical Connection faulty | Major | R39 | Fronthaul down or congested, wrong VLAN or MAC address, O-DU failure |
| 29 | Transceiver Fault | Critical | R39 | Failed, unplugged or incompatible optical module |
| 30 | Interface Fault | Major, critical | R33 | Failed port, damaged cable, wrong port settings |
| 31 | Unexpected C/U-plane message content fault | Major, minor, warning | R39 | Settings or software versions of O-DU and O-RU do not match, packets damaged or late |
| 32 | Triggering failure of antenna calibration | Major, critical | R33 | O-DU does not start the calibration, or the unit's self-calibration fails. Beams become inaccurate |
| 33 | Dying Gasp | Critical | R35 | Sudden loss of power |
| 34 | Clock source failure | Critical | R10 | Failed oscillator or clock input |
| 35 | Lost O-DU ID based Supervision | Major | R39 | O-DU restarted or failed, fronthaul or management link down |
| 36 | Rx Signal quality deteriorated | Major | R33 | Degraded receiver, water in connectors, strong interference |
| 37 | High IQ Power | Major, critical | – | O-DU sends a too strong digital signal: wrong gain or power settings |
| 38 | VSWR high | Minor, major | R4 | Loose, wet or damaged connector or feeder, faulty antenna |
| 39 | Certificate About to Expire | Minor, major | – | Automatic renewal is not set up or fails. Radio traffic is not affected yet |
| 40 | Certificate Expired | Critical | – | Not renewed in time. The management connection can be lost |
| 41 | Generic Hardware Failure | Critical, major, minor | R33 | Undefined hardware fault. Read the additional information of the alarm |

37, 39 and 40 are only listed, because they do not clearly explain low throughput.

**3GPP probable causes that support a check**

| Check | Probable causes |
|---|---|
| R7 | 308 Congestion |
| R10 | 64 Synchronization Source Mismatch; 66 Timing Problem; 506 Clock synchronization problem; 518 Loss of synchronization |
| R28 | 154 Out Of CPU Cycles; 310 CPU Cycles Limit Exceeded; 564 System resources overload |
| R33 | 51 Back Plane Failure; 55 Line Card Problem; 56 Multiplexer Problem; 59 Processor Problem; 61 Receiver Failure; 62 Replaceable Unit Missing; 63 Replaceable Unit Type Mismatch; 67 Transmitter Failure; 68 Trunk Card Problem; 69 Replaceable Unit Problem; 301 Adapter Error; 315 Equipment Malfunction; 340 Receive Failure; 354 Transmit Failure; 503 Antenna problem; 507 Combiner problem; 511 Excessive transmitter output power; 523 Receiver antenna fault; 525 Receiver multicoupler failure; 526 Reduced transmitter output power; 528 Timeslot hardware failure; 529 Transceiver problem; 532 Transmitter antenna failure; 533 Transmitter antenna not adjusted; 536 Transmitter off frequency |
| R34 | 102 Air Conditioning Failure; 107 Cooling Fan Failure; 117 Ventilation System Failure; 123 High Temperature; 321 Heating or Ventilation or Cooling System Problem; 350 Temperature Unacceptable; 510 Excessive receiver temperature; 512 Excessive transmitter temperature; 549 Cooling system failure |
| R35 | 58 Power Problem; 104 Battery Discharging; 105 Battery Failure; 106 Commercial Power Failure; 110 Fuse Failure; 111 Generator Failure; 112 Low Battery Threshold; 114 Rectifier Failure; 115 Rectifier High Voltage; 116 Rectifier Low F Voltage; 127 Low Fuel; 504 Battery breakdown; 505 Battery charging fault; 520 Mains breakdown with battery back-up; 521 Mains breakdown without battery back-up; 522 Power supply failure; 535 Transmitter low voltage or current; 551 External power supply failure |
| R36 | 152 Memory Mismatch; 153 Corrupt Data; 155 Software Environment Problem; 156 Software Download Failure; 302 Application Subsystem Failure; 307 Configuration or Customizing Error; 317 File Error; 332 Out of Memory; 346 Software Error; 347 Software Program Abnormally Terminated; 348 Software Program Error; 357 Version Mismatch; 508 Disk problem; 537 Database inconsistency; 538 File system call unsuccessful; 545 System call unsuccessful; 548 Watch dog timer expired |
| R52 | 1 Alarm Indication Signal (AIS); 3 Degraded Signal; 4 Far End Receiver Failure (FERF); 5 Framing Error; 6 Loss Of Frame (LOF); 7 Loss Of Pointer (LOP); 8 Loss Of Signal (LOS); 9 Payload Type Mismatch; 11 Remote Alarm Interface; 12 Excessive Bit Error Rate (EBER); 13 Path Trace Mismatch; 14 Unavailable; 15 Signal Label Mismatch; 16 Loss Of Multi Frame; 17 Communications Receive Failure; 18 Communications Transmit Failure; 60 Protection Path Failure; 306 Communication Subsystem Failure; 325 LAN Error; 327 Local Node Transmission Error; 342 Remote Node Transmission Error; 501 A-bis to BTS interface failure; 502 A-bis to TRX interface failure; 516 Line interface failure; 517 Link failure; 552 External transmission device failure; 570 Local alarm indication; 571 Remote alarm indication; 574 Transmission error |
| R53 | 120 Fire; 121 Flood; 124 High Wind; 125 Ice Build Up; 130 Low Temperature; 132 Smoke; 316 Excessive Vibration; 322 Humidity Unacceptable; 326 Leak Detection |

The other 90 are only listed, such as door contacts, security events and general messages like
"Threshold Crossed". All of them are in [alarm_lists.py](src/ran_rca/reasoning/alarm_lists.py).

## Understanding the Output

Each report starts with the affected entity, the period covered and the throughput
symptom, if throughput was supplied. It then lists [alarms](#standard-alarms) and
[sudden changes](#sudden-changes), and once for the whole report which checks fired and which did
not. "Checks without data" names those of M1 to M8 that could not be judged, so these causes are
not ruled out. R checks without data are left out. Each candidate includes:

- **Root cause candidate:** the code and description of the suspected cause
- **Found by:** the check behind the cause; missing if only text or a language model suggested it
- **Only during:** shown if the cause was found only in [part of a long incident](#short-faults)
- **Supporting evidence:** titles of the knowledge base entries behind the cause
- **Contradicting evidence:** reasons to doubt it, shown only when there are any
- **Confidence score:** a value from 0 to 1, and whether the candidate was verified

A candidate starts at 1.0. It loses 0.15 for each other fault that the
checks point to (effects such as low SINR do not count against a root cause), and 0.2
if there is no evidence from its own network layer. It is verified if it scores at
least 0.5 and has no contradicting evidence. These values can be changed in the
[settings file](configs/pipeline.yaml). The score is a rule-based indicator,
not a probability.

**Checks that describe the same fault count once** and appear as evidence for each other:

| Fault | Related checks |
|---|---|
| Busy cell | M1, R7, R8, R26, R28, R32 |
| Cell reaches too far | M6, R20, R25 |
| Data rate does not follow the signal | R13, R29 |
| Damaged antenna line or radio unit | R4, R15, R33 |
| Bad connector | R4, R48 |
| Neighbor cells disturb each other | R25, R47 |
| Overheating, or a power problem, with a hardware alarm | R33 with R34 or R35 |
| Carriers switched off | R14 with R17 or R51 |
| Slow link behind the site | R19, R38, R41, R52 |
| Fiber or link fault inside the site | R39, R52 |
| Poor 4G connection that also interrupts 5G | R54, R56, R57 |

This grouping is the project's own choice. Two real faults from the same row, such as an
overheated unit next to a separate hardware fault, are treated as one.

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
Checks that fired: speed_check, low_rb_check, handover_check
Checks that did not fire: none
Checks without data: distance_check, downtilt_check, interference_check, neighbor_check, transport_check

#1 (score=0.700)
Root cause candidate M4: Excessive UE mobility speed degrades throughput
Found by: speed_check
Supporting evidence: Frequent handovers and mobility-driven degradation
Confidence score: 0.700 (verified=True)

#2 (score=0.700)
Root cause candidate M1: Insufficient scheduled resource blocks
Found by: low_rb_check
Supporting evidence: Insufficient scheduled resource blocks
Confidence score: 0.700 (verified=True)

#3 (score=0.500)
Root cause candidate M2: Frequent handovers destabilize the connection
Found by: handover_check
Supporting evidence: Frequent handovers and mobility-driven degradation
Contradicting evidence: No direct evidence observed at layer 'rrc'
Confidence score: 0.500 (verified=False)
```

M2 is not verified because handovers belong to the RRC layer, and the only record
is labeled as MAC. If the record also holds RRC data, as here, label it
`"layer": ["mac", "rrc"]`.

### Short Faults

An average over many hours can hide a fault that lasted only one. Incidents longer than an hour
are therefore also examined in overlapping parts of 60 minutes. A cause found only in some parts
is added with the time:

```text
Only during: 2026-01-01T09:30:00+00:00 to 2026-01-01T11:15:00+00:00
```

- Set `short_fault_minutes` in the [settings file](configs/pipeline.yaml) to change the length of
  the parts, or to 0 to switch this off.
- A fault much shorter than a part can still be averaged away.
- `--ordered` and M8 do not use the parts, and a language model does not see them.

### Sudden Changes

The checks compare averages with fixed limits. A signal that drops from -85 to -100 dBm is
still within the limits, but something has happened. The report therefore also lists sudden
changes, with the time:

```text
Sudden change: serving_ss_rsrp_dbm of cell-1 fell from -85 to -100 at 2026-01-01T00:00:08+00:00
```

**A sudden change is not a cause.** It does not affect any score. Use the time to look for
what happened then, such as an alarm, work on site or a changed setting.

| Watched value | Smallest change |
|---|---|
| `serving_ss_rsrp_dbm`, `serving_ss_sinr_db`, `ul_sinr_db`, `ul_interference_dbm` | 6 dB |
| `dl_bler_pct`, leaving out nearly idle records | 20 percentage points |

- The 5 records before the change are compared with the 5 after it, so an incident needs at
  least 10 records with the value.
- The change must stand out from the usual scatter. Single outliers and gradual changes are not
  reported.
- Only the largest change of each value is listed, also if it is an improvement.
- Values of different serving cells (`serving_pci`) are not compared, so a handover is no change.
- Load and throughput are not watched, because they jump whenever a user starts a download.

The limits can be changed in the [settings file](configs/pipeline.yaml). See
[how well this works](#artificial-faults) on testbed data.

### Common Questions

| What you see | What it means |
|---|---|
| `no root cause candidates found` | No usable records were left. Check that each has an `entity_id` and a valid `timestamp` |
| `M0`, score 0.100 | Records were read, but no check fired. Check the attribute names and units |
| `verified=False` | No record is labeled with the cause's own layer, or too many checks fired at once |
| Several causes with equal scores | The evidence fits more than one cause. Collect more data before deciding |
| `Skipping unparsable ingestion record` | A record was left out; the message says why |
| `Ignoring non-numeric` | One value could not be read as a number; the rest of the record was still used |

## Using a Language Model

You can connect any model server that offers an OpenAI-style chat API, such as vLLM or
Ollama. Set its address and model name in a copy of
[`default.yaml`](configs/llm/default.yaml), then run:

```bash
rca-pipeline path/to/evidence.json --llm-config my-model.yaml
```

> **Your data is sent to that server.** The default address is your own machine. Before
> using a hosted service, check that you may share the evidence with it.

The rules run first. The model is then asked **two questions**, following the paper's two-step
explanation, and its answers are compared with the data:

| Step | What the model sees | What it is asked | What the program does with the answer |
|---|---|---|---|
| 1 | The evidence only | Which values point to a problem? | Drops every finding that is not in the data |
| 2 | The evidence, the confirmed findings, the check results, matching knowledge and the causes that are left | Which cause fits best, and which values show it? | [Checks the reason](#checking-the-models-reason) and applies the rules below |

A cause is ruled out before step 2 if its check was measured and did not fire. If a check fired and there
is no ticket or alarm text, only the causes with a positive check are left.

| The model picks | What happens |
|---|---|
| A cause that a check supports, with a reason that fits the data | If several causes have the same score, this one comes first |
| A cause that a check supports, with a wrong reason or no evidence | The reason is shown with its mistakes. The order does not change |
| A cause that no check supports, with a reason that fits the data | It is listed after the rule-based result with a score of at most 0.1, and is never verified |
| A cause that no check supports, with a wrong reason or no evidence | It is left out, and a warning is logged |
| Nothing usable, or the server fails | A warning is logged and the rule-based result is used |

With `--ordered`, the model is asked only when the four ordered checks leave the cause
open, and only about the causes that remain.

If the server needs a key, put it in an environment variable and give the variable's name
as `api_key_env`. Do not write the key in the file.

**With Ollama:** start it, run `ollama pull qwen2.5:1.5b`, and use these settings:

```yaml
model:
  name: "qwen2.5:1.5b"
  base_url: "http://localhost:11434/v1"
```

### Checking the Model's Reason

A model can give a convincing reason with values that do not exist. The report therefore says what was
found in the data and what was not. This is a real answer of Qwen2.5 1.5B:

```text
Language model's reason: High UE speed is associated with frequent handovers, ...
Values in this reason: found in the data: ue_speed_kmh=95. WRONG: no check supports M2: Frequent handovers destabilize the connection
```

| Checked | Counts as right | Counts as wrong |
|---|---|---|
| Values the model cites | A value from the records or their average, also rounded. A quote from a ticket or alarm | Another value, or a field without data |
| Other numbers in the sentence | A number from the evidence or the knowledge shown to the model | Any other number |
| Faults named in the sentence | One with a positive check, one that is denied, or the chosen cause itself | A fault that no check supports |

**A reason that passes is not proof.** The values are real, but the conclusion can still be wrong. Faults are
recognized by [known phrases](#more-about-the-checks), so an invented fault in other words is not noticed.

### Trials with Small Models

Qwen2.5 1.5B, the paper's base model without its training, was asked about 46 made-up cases in December 2026,
on a laptop without a GPU. "One question" is the earlier version of this project:

| | First set, 24 cases: one question | First set: two steps | Second set, 22 cases: one question | Second set: two steps |
|---|---|---|---|---|
| Model named a right cause | 4 of 20 faults | 19 of 20 | 3 of 18 faults | 16 of 18 |
| Its reason fitted the data | Not checked | 12 of 20 | Not checked | 2 of 18 |
| Model's false cause for a healthy cell appeared in the report | 4 of 4 | 3 of 4 | 4 of 4 | 2 of 4 |
| Final diagnosis right | 24 of 24 | 24 of 24 | 22 of 22 | 22 of 22 |
| Average time for each case | 20 s | 12 s | 16 s | 25 s |

- **Most of the gain comes from the rules, not from the model.** Usually only one check fired, so only that cause was
  left to choose. The model no longer contradicts the checks, but this does not show that it understands the fault.
- **Many of its reasons were wrong**, such as "frequent handovers" without any handover data. The report now says so.
- **It still blames healthy cells**, with true values and a wrong conclusion. Such a cause is listed last with a
  score of 0.1, and "no cause found" stays first.
- **The final diagnosis did not change**, because the rules decide.
- The first set was also used to improve the questions. The second set was new, but revealed that the model quoted
  empty headings as evidence. These were then removed. The first set was measured after that, the
  second before it. A repeat of the second set was stopped after 12 cases, all with the right cause and 4 with a
  reason that fitted.
- Times vary with what else the computer is doing. These cases are too few and too simple to measure accuracy.

**Can a small model read free-text tickets?** Not reliably. In December 2026, two models were
given [made-up tickets](tests/fixtures/free_text_tickets.jsonl) in everyday words, such as "the
radio relay to the hub drops whenever it pours". They had to pick one of 57 cause names, or none
(high speed and frequent handovers share a name).
These are the results for the 20 test tickets, 3 of which describe no fault:

| Method | Right | Wrong cause | Cause missed |
|---|---|---|---|
| This project's phrase search | 3 (only the tickets without a fault) | 0 | 17 |
| Qwen2.5 1.5B | 12 | 7 | 1 |
| Qwen2.5 3B | 11 | 7 | 2 |

An answer counted as right if it was any cause that fits the ticket. On the
15 other tickets, used while preparing the test, the 1.5B model got 4 right and the 3B model 9.
In earlier trials with different tickets, asking for codes such as M6 instead of plain names
gave at most 6 of 20 right. Because more than a third of the answers named
a wrong cause, this was not built into the pipeline. The [search by meaning](#searching-text-by-meaning)
is used instead.

### Searching Text by Meaning

The phrase search misses tickets in everyday words. As an option, an embedding model compares each
sentence of a ticket with example sentences for each cause. It only judges how similar two texts
are, so it cannot invent a cause, and it runs on an ordinary laptop. With Ollama:

```bash
ollama pull nomic-embed-text
rca-pipeline path/to/evidence.json --text-config configs/llm/text-search.yaml
```

- A suggestion scores at most 0.1 and is never verified, as with phrases. The report quotes the
  ticket and the example it resembles.
- Nothing is suggested if no example is close enough, if two causes are almost equally close, or if
  the ticket has a denial such as "not flooded" that the example lacks.
- Texts with a known phrase are left to the phrase search and are not sent to the server.
- If the server fails, only phrases are used, and the server is asked again after a minute.
- `--ordered` does not use it.

**Add your own solved tickets** under `examples` in the
[text search file](configs/llm/text-search.yaml). They can be in the words and abbreviations of your
company. Whether other languages work depends on the model; only English was tried.

**How well it works.** Measured in December 2026 with `nomic-embed-text` on made-up tickets. Those of
the last two rows were written by a different model (Qwen2.5 3B) from the description of each cause. Unclear
ones were left out and the fitting causes noted before anything was measured:

| Tickets with a fault | Phrases: right / wrong / missed | With meaning: right / wrong / missed |
|---|---|---|
| 62 written for this project | 0 / 0 / 62 | 25 / 0 / 37 |
| 54 written by the model, used to choose the limits | 3 / 0 / 51 | 11 / 0 / 43 |
| **98 written by the model, not used before** | **11 / 3 / 84** | **30 / 4 / 64** |

None of the 71 tickets without a clear fault led to a suggestion. **The last row is the fairest test: it
finds about a third of the causes and is seldom wrong.** The 62 tickets were already known when
the examples were written. With looser limits (0.65 instead of 0.75), a trial on the second group gave 9 wrong causes and
only 12 right ones. Real tickets are longer and less tidy, and have not been tried.

To repeat this, run `python scripts/evaluate_text_search.py configs/llm/text-search.yaml`.

## Measuring Accuracy

If you have cases with known causes, `rca-evaluate` shows how often the pipeline is right.
Put one case on each line, with the cause as `label`:

```text
{"id": "case-1", "label": "M4", "records": [{"entity_id": "cell-1", "timestamp": 0, "layer": "mac", "ue_speed_kmh": 95}]}
```

```bash
rca-evaluate tests/fixtures/labeled_cases.jsonl
```

It prints accuracy, macro-F1, accuracy for each cause and every wrong answer. It accepts
`--ordered`, `--config`, `--knowledge`, `--llm-config` and `--json`, so you can compare the
rules with and without a language model.

The bundled file has 67 made-up cases: 66 with one obvious fault and one healthy cell. The pipeline gets
all of them right, but this only shows that the command works. **It says nothing about
accuracy on real faults.**

Use the label `healthy` for cases without a fault. The command then also counts false alarms:
healthy cases for which it named a cause.

### TeleLogs Benchmark

[TeleLogs](https://huggingface.co/datasets/netop/TeleLogs) is the paper's main benchmark: simulated
drive tests with one known cause each. **It has not been measured here yet**, because each user must
request access with personal details. With access:

```bash
python scripts/convert_telelogs.py test.json cases.jsonl
rca-evaluate cases.jsonl
rca-evaluate cases.jsonl --ordered
```

The converter was written from the sample question in the
[TeleLogs paper](https://arxiv.org/abs/2507.21974). For that one sample, the pipeline gives the
paper's answer. The field names `question` and `answer` are assumed; use `--question-key` and
`--answer-key` if they differ. The converter stops with an error at anything it does not recognize.

These choices are this project's own and affect the result:

- Details of the serving cell are only used where the throughput is below 600 Mbps.
- The speed of a neighbor cell is not in the data. It is estimated from the places where that
  neighbor was the serving cell.
- "Overlapping coverage from other sites" is counted as R25, which `--ordered` leaves out.

The authors ask not to share the dataset, so keep the files and converted cases out of this repository.

### First Run on Real Measurements

[TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS) is an open dataset recorded
on a 5G testbed. Its raw measurements were split into periods of 12.8 seconds. Only four of its
columns match this project's fields: signal strength, uplink signal quality, block errors and
resource block use. Of all the checks, only R2, R6 and R7 could therefore be tested.

| Condition | Periods | No cause found | R2 block errors | R6 weak signal | R7 overloaded |
|---|---|---|---|---|---|
| Normal, zone A | 2343 | 2261 | 82 | 0 | 0 |
| Normal, zone B | 2343 | 862 | 271 | 1435 | 0 |
| Normal, zone C | 2343 | 4 | 310 | 2337 | 0 |
| Moving user | 234 | 7 | 110 | 225 | 0 |
| Congested, all zones | 702 | 695 | 3 | 5 | **0** |
| Jammer on | 223 | **223** | 0 | 0 | 0 |
| Jammer off, same recording | 11 | 10 | 1 | 0 | 0 |

A period can have several causes.

- **Congestion was missed every time.** R7 expects more than 90% of the resource blocks to be in
  use, but the average never exceeded 61%. Normal downloads reached the same level, so a lower
  limit would only cause false alarms.
- **Congestion did slow down file downloads.** The typical amount of data sent was 38% to 42% lower
  than in normal downloads, although the signal was not weaker. In the streaming recordings, the
  congested periods carried more data than the normal ones, so no slowdown is visible.
- **R7 has since been improved, but not tested on real data.** It now also uses the
  [number of users and their speed](#overloaded-cell-r7). This dataset has no user counts, so the
  result above is unchanged.
- **Jamming was missed every time.** The data has no measurement of uplink interference, which
  R9 and R49 need.
- **Weak signal was reported in normal periods.** The signal in zones B and C really was often below
  the limit of -110 dBm, but the dataset counts this as normal. A weak signal is not always a fault.
- **One weakness was fixed.** Almost idle periods showed block error rates of up to 100%, because
  hardly any blocks were sent. R2 now ignores records with less than 1% resource block use.

This is one small testbed, not an operator's network, and no accuracy can be computed from it.
To repeat the run, which downloads about 140 MB with `curl`:

```bash
python scripts/evaluate_telecomts.py telecomts-data --download
```

### Artificial Faults

TelecomTS also has 956 samples in which its authors edited an artificial fault into part of a
normal recording. The checks ran on the edited part and on the unchanged rest of each sample.
Only a difference between the two can be due to the fault. The table covers the 558 samples in
which both parts last at least one second. It shows in how many samples a check fired,
as edited part / unchanged rest:

| Artificial fault | Samples | R2 block errors | R6 weak signal | R7 overloaded |
|---|---|---|---|---|
| Antenna failure | 84 | 0 / 0 | 57 / 52 | 3 / 4 |
| Buffer overflow | 71 | 0 / 0 | 55 / 55 | 0 / 0 |
| Interference from other cells, mild | 69 | 0 / 1 | 50 / 40 | 0 / 0 |
| Interference from other cells, severe | 56 | 1 / 0 | 32 / 21 | 10 / 0 |
| Doppler shift | 50 | 0 / 0 | 37 / 37 | 0 / 0 |
| Too frequent handovers | 41 | 3 / 3 | 25 / 25 | 0 / 0 |
| Faulty RF filters | 61 | 0 / 0 | 31 / 28 | 7 / 7 |
| Congestion, gradual | 49 | 0 / 0 | 27 / 25 | 3 / 3 |
| Congestion, sudden | 37 | 0 / 0 | 19 / 19 | 0 / 0 |
| Resource allocation bugs | 40 | 0 / 0 | 20 / 20 | 0 / 3 |

- **The faults were practically not recognized.** Most checks fired about as often without the
  fault as with it. Interference from other cells made the largest difference, but was reported as
  weak signal or overload, which is the wrong cause.
- **Congestion is the only fault that these three checks could have named.** R7 fired in 3 of 86
  samples, and in just as many unchanged parts. The other faults need data that is not included,
  such as the number of handovers or the user's speed.
- **The reason is the method.** The faults are changes compared with a moment before, such as 30%
  more load. The checks compare averages with fixed limits and do not notice such changes.

No check was adjusted to these faults, because that would teach it how the samples were made and
not how real faults look.

**Sudden changes** were added after this result and do better, but only for faults that change
the signal abruptly. The settings were chosen with zone A only. This table shows zones B and C.
A fault counts as found if a change was reported within half a second of its start or end:

| Artificial fault | Samples | Found |
|---|---|---|
| Antenna failure | 70 | 56 (80%) |
| Interference from other cells, severe | 49 | 31 (63%) |
| Faulty RF filters | 66 | 17 (26%) |
| Interference from other cells, mild | 105 | 5 (5%) |
| Too frequent handovers | 51 | 3 (6%) |
| Congestion, gradual or sudden | 98 | 4 (4%) |
| Buffer overflow | 117 | 1 (1%) |
| Doppler shift, resource allocation bugs | 89 | 0 |

In the real recordings, some change was reported in these shares of the 12.8-second periods:

| Condition | Periods with a sudden change |
|---|---|
| Normal, zone A | 85 of 2343 (4%) |
| Normal, zones B and C | 389 of 4686 (8%) |
| Congested | 33 of 702 (5%) |
| Jammer on | 22 of 223 (10%) |
| Moving user | 219 of 234 (94%) |

- **Normal periods are not free of changes.** The signal can really jump there, but no fault is
  behind it. A moving user has such jumps nearly all the time, so they mean little there.
- **Jamming still goes unnoticed.** Changes are hardly more frequent than in normal periods.
- One fix to the method was made after zones B and C had been looked at once. It was prompted by
  made-up test cases, and the settings stayed the same.
- The values were measured ten times a second. How this works with 15-minute counters is unknown.

To repeat this run, add `--synthetic` to the command above. It downloads about 45 MB.

### Commercial 5G Network

A public [dataset of University College Cork](https://github.com/uccmisl/5Gdataset) was recorded with
a phone in the 5G network of an Irish operator, in 2019 and 2020. It has no fault labels, so accuracy cannot
be measured. Instead, slow and fast minutes of file downloads are compared, because a download
takes all the speed it can get. A useful check should fire more often in slow minutes. The 20 recordings
are split in two halves, to see whether a difference is stable:

| Check | First half: slow / fast minutes | Second half: slow / fast minutes |
|---|---|---|
| M4 high speed | 41% / 21% | 21% / 17% |
| M2 frequent handovers | 12% / 10% | 7% / 7% |
| R1 low SINR | 10% / 22% | 12% / 5% |
| No cause found (M0) | 50% / 58% | 68% / 77% |

- **Only M4 points the same way in both halves**, and in the second one only slightly.
- **Many causes are named in fast minutes too**, so a cause in the report does not mean that it lowered
  the speed there.
- No minute was below the limit for weak signal (R6), so that limit remains untested.
- Other limits for SINR, signal strength, channel quality and speed were tried as well. None separated slow
  from fast minutes in both halves, so **no limit was changed**. Load was not recorded and probably explains
  much of the difference.
- The signal values may belong to the 4G anchor cell in part, which the dataset does not say.

To repeat this, run `python scripts/evaluate_ucc5g.py ucc-data --download`. It downloads 2 MB.

## Training a Model

The code for the paper's training and its baselines is included. It has the paper's settings as
defaults: Qwen2.5-1.5B-Instruct, LoRA on the last four blocks, 12 epochs, learning rate 1e-5 and
batch size 2. The LoRA rank, its scale, the clipping value and the size of the LSTM are not stated in the
paper and are this project's choice.

```bash
pip install -e ".[train]"
python scripts/train_model.py seka train.jsonl test.jsonl --output results/seka
```

| Method | What it is |
|---|---|
| `seka` | Structured input, and answers with checks and explanation |
| `structured` | Structured input, answers with the cause only |
| `explanation` | Raw table as input, answers with checks and explanation |
| `vanilla` | Raw table as input, answers with the cause only |
| `prompt` | The untrained model |
| `lstm` | A small network without language |

The files are case files as for `rca-evaluate`. With access to TeleLogs, create them with the
[converter](#telelogs-benchmark). A GPU is needed for the paper's model. The paper averages ten runs, so
repeat with `--seed 0` to `--seed 9`.

**Try it without TeleLogs.** This writes simulated drive tests in which exactly one rule is broken:

```bash
python scripts/simulate_cases.py train.jsonl 120 --seed 1
python scripts/simulate_cases.py test.jsonl 40 --seed 2
```

**First trial.** In December 2026, the code was tried on a laptop without a GPU, with 120 simulated cases for
training and 40 others for testing. The model was SmolLM2-135M-Instruct, less than a tenth the size of the paper's. It was
trained once for 4 epochs, with a learning rate of 5e-4:

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Untrained model (`prompt`) | 0.000 | 0.000 |
| SEKA-FT (`seka`) | 0.125 | 0.028 |
| LSTM (`lstm`, its own settings: 60 epochs, learning rate 3e-3) | 0.900 | 0.878 |

- **SEKA-FT did not produce a useful model here.** It learned the answer format, but gave the same cause (R25)
  for all 40 cases, which is right for 5 of them.
- **The untrained model** never used the requested answer format, so all its answers counted as wrong.
- **A second check** trained the model on only 8 cases, one per cause, for 25 epochs at a learning rate
  of 2e-3. Asked about the same 8 cases, it gave four different causes and was right for 4. So the training does
  change the answers, but this model did not even learn 8 cases completely.
- `structured`, `explanation` and `vanilla` have not been compared yet.

**This shows that the training runs from start to finish, not how good the method is.** The model is tiny, the
training was short, and the simulated cases are far easier than TeleLogs: the LSTM reaches 0.132 there in the
paper. The numbers cannot be compared with the paper's.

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

**Use another kind of model.** Pass any object with a `complete(system, user)` method that
returns text to `LLMReasoningEngine` in [`engine.py`](src/ran_rca/llm/engine.py), and use
that as the `engine`.

**Prepare training data for other tools.** `build_training_example` creates examples in the paper's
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

Each CI run also builds the package and attaches the files to the run as `python-package`.

**Publishing.** Nothing has been published yet, neither on PyPI nor as a Docker image. Only the owner of
the repository can do it:

1. Change `version` in [`pyproject.toml`](pyproject.toml), and push a matching tag, such as `v0.1.0`. This
   starts the [release workflow](.github/workflows/release.yml), which tests the Docker image and publishes it
   to the GitHub container registry.
2. For PyPI, create an account there once and add a "trusted publisher" for the project
   `llm-enabled-rca-for-ran`, with this repository, the workflow `pypi.yml` and the environment `pypi`. No
   password is stored in the repository.
3. On the Actions page, start the workflow [Publish to PyPI](.github/workflows/pypi.yml) for the tag.

A version on PyPI can never be replaced, only withdrawn.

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
| Is small enough to read and change quickly | Runs as a single process, so it is not built for very large volumes |
| Can add a language model without giving it the final word | A small untrained model is often wrong, so it adds little yet |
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
| Separate diagnosis per entity and time | Unrelated faults stay apart | A fault that spreads over several cells appears as several related incidents |
| Operator makes the final decision | Safer, and builds trust | No automatic repair |

## Limitations

**Scope**

- It explains low throughput. Dropped calls, failed connections, voice quality and delay are
  covered only where they also slow users down.
- It is written for 5G. Of 4G, it only looks at the [anchor cell](#4g-anchor-cell-r54-to-r57) of non-standalone 5G.
- 6G, millimeter-wave limits, low-latency services, RedCap devices, satellite access and O-RAN controllers
  are [not covered](#5g-and-6g-coverage).
- It only finds the causes listed under [Diagnostic Checks](#diagnostic-checks). An unknown fault
  gives `M0`, or a wrong cause if it looks like a known one.
- It suggests causes but no detailed repair steps, and it changes nothing in the network.

**Accuracy and evidence**

- Its accuracy on real faults is unknown. In [testbed data](#first-run-on-real-measurements), it
  missed congestion and jamming, and most [artificial faults](#artificial-faults).
- Nearly all limits are rules of thumb, and only six checks have met real measurements. In a
  [commercial 5G network](#commercial-5g-network), causes were named in 23 to 42% of the fast minutes too.
- The made-up test cases were written together with the checks, so passing them proves little.
- `verified` means that a check fired, evidence from its layer is present and the score is high
  enough. It does not mean that the cause was confirmed.
- The score does not consider how much data there is. One single record can give a score of 1.0.
- `M0` does not mean that a cell is healthy. The data for the right check may be missing.
- The report names those of M1 to M8 that had no data. Missing data for the R checks is not shown.

**How the checks work**

- Most checks average a value over the whole incident and over [parts of an hour](#short-faults).
  A fault that lasts only a few minutes can still be missed.
- With hourly counters, each hour becomes its own incident with one record. Checks that need
  several records, such as R48 and [sudden changes](#sudden-changes), then cannot work. Raise
  `time_window_minutes` to join the hours.
- [Sudden changes](#sudden-changes) are reported without a cause. Gradual changes that stay within
  the limits are not noticed.
- M1 expects at least 160 resource blocks, the paper's value. A narrow carrier cannot reach that,
  so M1 always fires there unless `carrier_rbs` is supplied. The 59% limit is a rule of thumb.
- R10, R17, R33, R51 to R53 and parts of R35, R36 and R45 only repeat what another system reports.
- R48 to R50 and some others need detailed measurements that many networks do not collect.
- Checks that [describe the same fault](#understanding-the-output) support each other, so two
  separate faults of that kind can look like one.

**Input data**

- [Suspicious units](#imperfect-data) are only noticed for impossible values and for loads that
  never exceed 1. A block error rate given as 0.9 instead of 90 percent still looks healthy,
  because 0.9 percent is a normal value.
- [Standard alarms](#standard-alarms) must be supplied as fields. The program does not connect to
  equipment or read NETCONF messages, and vendor-specific alarms are only listed.
- An alarm shows what the equipment noticed. The fault behind it may be somewhere else.
- Names must match exactly. `Cell-1` and `cell-1` are treated as two cells, with a warning.
- Without a correct `layer`, a cause is found but not verified in most cases.
- Times without a zone are read as UTC, and clocks of different systems are assumed to agree.
- Numbers with a thousands separator, such as `1,234`, are ignored with a warning.
- File import covers CSV and 3GPP XML, not Excel or other vendor formats, and has not been tried
  with a real vendor export.
- Connections between cells need sites, links or neighbor lists in the data. In data from distant
  regions, a reused PCI can link the wrong cells.

**Text, knowledge and language models**

- Alarm, log and ticket text is searched for known English phrases and those you add. Other wording
  needs the optional [search by meaning](#searching-text-by-meaning), which still misses about two thirds of
  such tickets. Unusual denials can be misread.
- Reports are in English only.
- The built-in knowledge base is a small sample written for this project. No 3GPP specifications or
  manuals are included. Your own documents must be text files and are searched by keyword only.
- Knowledge entries explain a cause but do not affect its score.
- Only [small language models](#trials-with-small-models) were tried, and they made many mistakes.
  A model can answer differently each time. The [check of its reason](#checking-the-models-reason) finds invented
  values, but not every false statement and no wrong conclusion.
- The model gets no similar solved cases. It cannot ask for more data, run a check itself or recommend a repair.
- The model sees at most 200 records of an incident: alarms, texts and settings first, then an even
  selection of measurements. The checks use all of them.
- The paper's trained model, SEKA-FT, is not included. Its results do not apply to this code. The
  [training code](#training-a-model) was only tried with a tiny model on simulated
  cases, and gave no useful model.

**Operation, scale and privacy**

- It is a command and a Python package. There is no web page, database, user management or alerting.
- It does not learn from corrections, and a live feed forgets everything when it is restarted.
- It runs as one process and keeps all records in memory. In a small test on a laptop, 8000 cells
  with four records each took about 3 seconds.
- A live feed must arrive as JSON Lines. Records more than a day in the future are ignored.
  A smaller clock error can still make later records look old, so that they are ignored.
- A live feed forgets a cell, with its settings, when nothing arrives from it for a day.
- Data is not anonymized. Reports contain cell names, and warnings can contain whole records.
- With a language model, the evidence leaves the program. An address starting with `http://` is
  accepted with a warning, and sends it unencrypted.
- The automated tests run on Linux, macOS and Windows, but Docker and the package build are only
  tested on Linux.

## Technical Debt

This section lists shortcuts in the code, tests and documentation that will cost extra work later. It
does not repeat what is described elsewhere:

- what the tool cannot do for a user: [Limitations](#limitations)
- features and measurements still to come: the ❌ and 🟡 rows of the [work items](#work-items)

| Priority | Debt | Why it matters | What would settle it |
|---|---|---|---|
| High | Rules and test cases have the same author | A wrong idea about a fault is in both, so no test fails | Cases from someone else, best of all solved incidents |
| High | One set of limits applies to all cells | Low band, mid band and millimeter wave need different limits | Limits for each band or group of cells in the settings file |
| Medium | The language model and the search by meaning are only tested with stand-ins | A change that confuses a real model goes unnoticed | A small real model in a scheduled CI job |
| Medium | A new check must be entered in up to six files | One of them is easily forgotten; tests find only some of these gaps | One definition for each check, from which the rest is derived |
| Medium | Text recognition lags behind the checks: 30 of 65 causes have no built-in phrase, and 6 besides M8 have no example sentence for the search by meaning | Tickets about these causes are recognized less often or not at all | More phrases and examples, then a new measurement on unseen tickets |
| Medium | Numbers and lists in this README are updated by hand | They can become outdated without anyone noticing | A documentation check in CI |
| Low | The `evaluate_*` scripts have no automated tests | They can break when the package changes | Tests with a few sample records |
| Low | The file tree is kept in this README and in the [paper notes](docs/paper/AI-ML-or-LLM-RCA.md) | Each new file needs two edits | Keep it in one place |

## Future Improvements

The [next steps](#work-items) come first. After those:

1. Test the improved congestion check on real cells with user counts
2. Notice gradual changes, and link sudden ones to standard alarms or changed settings at the same time
3. Compare interference between sites, for example to confirm ducting
4. Close the gaps in the [5G coverage](#5g-and-6g-coverage), starting with the X2 link

These are ideas, not commitments, and have no fixed dates.

## Conclusion

The project began with a paper's claim: an LLM can help find network faults only if its
reasoning is tied to evidence. The repository now shows that idea as working code.

- **What it achieves:** raw records become a ranked list of causes. Each cause shows the
  checks and evidence behind it, and nothing is verified without a measurement. A language
  model can take part, but the rules check its choice.
- **What it does not show yet:** how accurate it is. It has not been measured on real or
  benchmark data, the checks missed congestion, jamming and artificial faults in testbed data, small language models made many mistakes in first trials, and SEKA-FT has
  only been tried here with a tiny model on simulated cases, without a useful result. The paper's strong results belong to the paper's model, not to this
  code.
- **What comes next:** measuring accuracy on real incidents and on TeleLogs. That result should decide whether
  better rules, a language model or a trained model is the best next step.

Until then, use it to learn, experiment and build on, with an engineer making the final
decision.

## Repository Structure

```text
LLM-enabled-RCA-for-RAN/
├── .github/workflows/
│   ├── ci.yml                    # CI: tests and smoke runs
│   ├── release.yml               # Publishes the Docker image for a version tag
│   └── pypi.yml                  # Publishes the package to PyPI, started by hand
├── README.md
├── LICENSE
├── Dockerfile                    # Command image and full project image
├── .dockerignore
├── MANIFEST.in                   # Extra files for the source package
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── pipeline.yaml             # Pipeline settings with their default values
│   ├── import/                   # Mappings for CSV and 3GPP XML files
│   └── llm/
│       ├── default.yaml          # Language model connection; paper's training settings
│       └── text-search.yaml      # Search of ticket text by meaning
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
│   ├── run_pipeline.sh           # Run the pipeline from the command line
│   ├── convert_telelogs.py       # Turn TeleLogs questions into labeled cases
│   ├── simulate_cases.py         # Write simulated drive tests
│   ├── train_model.py            # Train and test SEKA-FT or a baseline
│   ├── evaluate_ucc5g.py         # Run the checks on a commercial 5G network's data
│   ├── evaluate_text_search.py   # Measure how well free-text tickets are understood
│   └── evaluate_telecomts.py     # Run the checks on real testbed measurements
├── src/
│   └── ran_rca/                  # Python package
│       ├── common/               # Shared data models (Evidence, RootCauseHypothesis, ...)
│       ├── ingestion/            # Normalizes heterogeneous telemetry
│       │   ├── normalizer.py     # Turns records into evidence
│       │   ├── fields.py         # Known field names and believable values
│       │   └── importer.py       # Reads CSV and 3GPP XML files
│       ├── correlation/          # Cross-layer / cross-time evidence correlation
│       │   ├── correlator.py     # Groups evidence by entity and time
│       │   └── topology.py       # Works out which entities are connected
│       ├── retrieval/            # Knowledge base retrieval (RAG-style grounding)
│       │   ├── documents.py      # Knowledge entries
│       │   ├── entries.py        # More built-in entries, for R20 to R57
│       │   └── retriever.py      # Search and lookup
│       ├── prompts/              # Prompt templates / explanation builders
│       ├── reasoning/            # Candidate root-cause generation & ranking
│       │   ├── checks.py         # True/false diagnostic checks and thresholds
│       │   ├── added_checks.py   # Checks that are not in the paper
│       │   ├── changes.py        # Sudden changes compared with earlier values
│       │   ├── periods.py        # Short faults in long incidents
│       │   ├── alarms.py         # Recognizes standard alarms
│       │   ├── alarm_lists.py    # The O-RAN and 3GPP alarm lists
│       │   ├── values.py         # Reads numbers, ignoring bad ones
│       │   ├── causes.py         # Root-cause catalogue
│       │   ├── decision_path.py  # The paper's ordered checks
│       │   ├── text_hints.py     # Mentions of causes in alarm and ticket text
│       │   └── engine.py         # Candidate generation and ranking
│       ├── llm/                  # Optional language model step
│       │   ├── client.py         # Talks to an OpenAI-style API
│       │   ├── text_search.py    # Finds causes in tickets by meaning
│       │   ├── text_examples.py  # Example sentences for each cause
│       │   ├── reason_check.py   # Compares the model's reason with the data
│       │   └── engine.py         # Asks the model and checks its choice
│       ├── validation/           # Evidence-grounded hypothesis verification
│       ├── training/             # Training a model as in the paper
│       │   ├── examples.py       # Training examples in the paper's format
│       │   ├── variants.py       # Inputs and answers of the four training variants
│       │   ├── finetune.py       # LoRA training and answering
│       │   ├── lstm.py           # Baseline without a language model
│       │   └── simulate.py       # Simulated drive tests with known causes
│       ├── evaluation/           # Accuracy, macro-F1 and significance tests
│       │   ├── metrics.py        # The measures
│       │   ├── telelogs.py       # Converts TeleLogs questions
│       │   └── benchmark.py      # Runs them on labeled cases
│       └── api/                  # Pipeline entry point & CLI
│           ├── config.py         # Reads the settings file
│           ├── pipeline.py       # run_pipeline() and run_incidents()
│           ├── live.py           # Diagnoses a continuous feed
│           ├── cli.py            # rca-pipeline command
│           └── evaluate_cli.py   # rca-evaluate command
└── tests/
    ├── fixtures/                 # Sample evidence data
    ├── test_ingestion.py         # Data ingestion
    ├── test_importer.py          # CSV and 3GPP XML files
    ├── test_correlation.py       # Correlation across evidence
    ├── test_reasoning.py         # Root cause reasoning
    ├── test_validation.py        # Evidence-grounded verification
    ├── test_multi_layer.py       # Records that cover several network layers
    ├── test_paper_alignment.py   # Decision path, PCI rule, M7 and evidence blocks
    ├── test_training_and_evaluation.py  # Training examples and metrics
    ├── test_training.py          # Simulated cases, training variants and training
    ├── test_incidents_and_config.py  # Separate incidents, settings, JSON and errors
    ├── test_messy_input.py       # Mixed timestamps and badly formatted values
    ├── test_llm.py               # Language model step, with stand-in models
    ├── test_text_search.py       # Search by meaning, with a stand-in model
    ├── test_knowledge_and_text.py  # Document search, text, tilt, related incidents
    ├── test_added_checks.py      # Checks R1 to R57
    ├── test_anchor.py            # The 4G anchor cell of non-standalone 5G
    ├── test_alarms.py            # Standard O-RAN and 3GPP alarms
    ├── test_fields.py            # Warnings about likely mistakes in the data
    ├── test_periods.py           # Short faults in long incidents
    ├── test_topology.py          # Links between connected cells
    ├── test_changes.py           # Sudden changes
    ├── test_live.py              # Continuous feeds
    ├── test_benchmark.py         # Accuracy on labeled cases
    ├── test_telelogs.py          # Conversion of TeleLogs questions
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
every push to `main`, with the tests on Python 3.12, 3.13, 3.14 and 3.15 under Linux, and on 3.12
under macOS and Windows. It also builds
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
- **The TelecomTS dataset:** Austin Feng and others, released under the MIT license. It is
  described in [their paper](https://arxiv.org/abs/2510.06063) and is not included here.

## License

The code is licensed under the [GNU General Public License v3.0](LICENSE). You may
use, change and share it, including commercially. If you distribute it or a modified
version, you must provide the source code under the same license.

The paper is a separate work by its authors, who released it under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
