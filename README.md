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
  - [Objective, Purpose and Vision](#objective-purpose-and-vision)
  - [Current Status](#current-status)
  - [Why Structured RCA](#why-structured-rca)
  - [From the Paper to the Code](#from-the-paper-to-the-code)
  - [How It Works](#how-it-works)
- **Using it**
  - [Quick Start](#quick-start)
  - [Usage](#usage)
  - [Input Format](#input-format)
  - [Diagnostic Checks](#diagnostic-checks)
  - [Understanding the Output](#understanding-the-output)
  - [Extending the Pipeline](#extending-the-pipeline)
- **Assessment**
  - [Benefits for Operators](#benefits-for-operators)
  - [Advantages and Disadvantages](#advantages-and-disadvantages)
  - [Design Trade-offs](#design-trade-offs)
  - [Limitations](#limitations)
  - [Technical Debt](#technical-debt)
  - [Future Improvements](#future-improvements)
- **Reference**
  - [Paper Results](#paper-results)
  - [Repository Structure](#repository-structure)
  - [Development](#development)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [Disclaimer](#disclaimer)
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
| Knowledge base | Basic: five built-in entries, looked up by tag |
| Prompt templates | Available, but not used by the pipeline |
| LLM configuration file | Example only; not loaded by the code |
| LLM-based reasoning | Not implemented; reasoning uses fixed rules |
| SEKA-FT training code and model | Not included |
| Evaluation on TeleLogs or TelecomTS | Not done for this code |

## Why Structured RCA

The paper describes telecom RCA as moving through three approaches:

| Approach | Strength | Weakness |
|---|---|---|
| Rule-based expert systems | Transparent and predictable | Rules are maintained by hand and hard to scale |
| Machine learning classifiers | Learn patterns from large volumes of telemetry | Output a label without explaining it; struggle with unseen faults |
| Large language models | Reason in steps, combine knowledge across domains and explain themselves | Can hallucinate, reason inconsistently or rely on superficial correlations |

The paper's answer is to control *how* a model gets from evidence to a decision:
put the evidence in a consistent form, work through explicit checks, and tie the
explanation back to what was observed.

## From the Paper to the Code

The paper proposes SEKA-FT (Structured Evidence- and Knowledge-Aligned
Fine-Tuning), a method for training a small LLM to diagnose faults this way. This
repository applies the same ideas as ordinary code, without the model training:

| SEKA-FT component | Purpose | Counterpart here |
|---|---|---|
| Canonical context structuring | Present mixed telemetry in one consistent form | `Evidence` records and the prompt context builder |
| Decision-path control | Run intermediate checks before choosing a cause | Seven diagnostic checks in the reasoning engine |
| Evidence- and knowledge-anchored explanations | Show why a cause was chosen | Knowledge base references, validation and `explain()` reports |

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
| Reasoning | [`reasoning`](src/ran_rca/reasoning/) | Runs seven yes/no checks on the evidence and creates one candidate cause for each check that fires. After validation, it ranks the candidates by score. |
| Validation | [`validation`](src/ran_rca/validation/) | Lowers a candidate's score when other checks also fired or when its network layer has no evidence, then marks it verified or not. |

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

#1 (score=1.000)
Root cause candidate M3: Aggressive serving-cell downtilt causes edge coverage loss
Diagnostic checks: speed_check=False, low_rb_check=False, handover_check=False, distance_check=False, downtilt_check=True, interference_check=False, transport_check=False
Supporting evidence: Serving cell downtilt and edge coverage loss
Confidence score: 1.000 (verified=True)
```

## Usage

**Command line**

```bash
rca-pipeline path/to/evidence.json --incident-id my-incident
```

To run from a checkout without installing the package, use
`./scripts/run_pipeline.sh`. It takes the same arguments, and runs the bundled
sample if you give none.

**Python**

```python
from ran_rca.api.cli import run_pipeline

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
objects in `result.ranked_hypotheses`, for use in your own tools.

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
| Any other field | No | Kept as a telemetry attribute and used by the diagnostic checks |

Records without a required field, or with an invalid timestamp, are skipped with
a logged warning. Use one timestamp style throughout a file: mixing times with and
without a time zone causes an error.

## Diagnostic Checks

Each check asks one question a RAN engineer would ask while troubleshooting. Codes
M1 to M6 follow the paper's example case. The handover and downtilt thresholds,
and all of M8, are specific to this implementation.

| Code | Root cause | Fires when |
|---|---|---|
| M1 | Insufficient scheduled resource blocks | Average `scheduled_rbs` is below 160 |
| M2 | Frequent handovers | `handover_count` is 3 or more |
| M3 | Aggressive serving-cell downtilt | `mechanical_downtilt_deg` is above 20 |
| M4 | Excessive UE speed | `ue_speed_kmh` is above 40 |
| M5 | PCI collision interference | `pci_mod_collision` is `true` |
| M6 | Serving-cell coverage overshoot | `ue_distance_km` is above 1.0 |
| M8 | Transport-layer bottleneck | Transport evidence appears alongside another layer |

If no check fires, the pipeline returns a low-confidence `M0` (undetermined)
result instead of guessing. To tune the numeric thresholds, pass a
`DiagnosticThresholds` object to
[`ReasoningEngine`](src/ran_rca/reasoning/engine.py).

M7 in the paper (a neighboring cell offers higher throughput) is not implemented.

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
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, transport_check=False
Supporting evidence: Frequent handovers and mobility-driven degradation
Confidence score: 0.700 (verified=True)

#2 (score=0.700)
Root cause candidate M1: Insufficient scheduled resource blocks
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, transport_check=False
Supporting evidence: Insufficient scheduled resource blocks
Confidence score: 0.700 (verified=True)

#3 (score=0.500)
Root cause candidate M2: Frequent handovers destabilize the connection
Diagnostic checks: speed_check=True, low_rb_check=True, handover_check=True, distance_check=False, downtilt_check=False, interference_check=False, transport_check=False
Supporting evidence: Frequent handovers and mobility-driven degradation
Contradicting evidence: No direct evidence observed at layer 'rrc'
Confidence score: 0.500 (verified=False)
```

M2 is not verified because handovers belong to the RRC layer, and the only record
came from the MAC layer. More evidence from that layer would help settle it.

## Extending the Pipeline

**Tune the thresholds and add knowledge.** Pass your own engine to `run_pipeline`:

```python
from ran_rca.api.cli import run_pipeline
from ran_rca.reasoning.engine import DiagnosticThresholds, ReasoningEngine
from ran_rca.retrieval.retriever import KnowledgeBase, KnowledgeDocument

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

**Add a diagnostic check.** Add the test to `run_diagnostic_checks` and its root
cause to `_CHECK_TO_HYPOTHESIS`, both in
[`engine.py`](src/ran_rca/reasoning/engine.py).

**Connect an LLM.** `build_hypothesis_prompt` in
[`templates.py`](src/ran_rca/prompts/templates.py) turns correlated evidence and a
list of candidate causes into a prompt. Send it to your model, convert the answer
into `RootCauseHypothesis` objects, and keep the validation stage. Validation
relies on each hypothesis's `checks`, so fill those in from
`run_diagnostic_checks`.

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
  M7, a faster neighboring cell, is not one of them.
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
| Timestamps with and without a time zone cannot be mixed | The run stops with an error |
| KPI values are not type-checked | A number stored as text, such as `"90"`, stops the run with an error |
| Time-window groups are merged again before reasoning | Events months apart, or from different cells, are diagnosed together |
| Unknown record types are treated as KPIs | Mislabeled data goes unnoticed |
| Scoring penalties are fixed in the code | They cannot be tuned like the thresholds |
| Prompt templates have no tests | Changes could break them unnoticed |
| PyYAML is a dependency but is not used | An unnecessary install |
| Dependencies are listed in both `pyproject.toml` and `requirements.txt` | The two lists can drift apart |
| CI has no linting or type checking | Style and type errors can slip through |

## Future Improvements

**Near term**

- Fix the timestamp and KPI type errors
- Diagnose each entity and time window separately
- Add the missing M7 check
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

## Paper Results

These figures are reported in the paper for its SEKA-FT model, which is based on
Qwen2.5-1.5B-Instruct. They were not produced by the code in this repository.

- **TeleLogs**, the main benchmark, combines drive-test measurements with cell
  engineering parameters.
- **TelecomTS** contains detailed KPI time series from a lab 5G testbed.

| Dataset | SEKA-FT accuracy | SEKA-FT macro-F1 | Best baseline accuracy |
|---|---|---|---|
| TeleLogs | **0.942 ± 0.006** | **0.937 ± 0.007** | 0.256 ± 0.018 |
| TelecomTS | **0.647 ± 0.004** | **0.615 ± 0.005** | 0.132 ± 0.009 |

The best baseline on both datasets is supervised fine-tuning with structured
input. In the paper's tests, the fine-tuned 1.5B model also outperformed a 32B model
that was only prompted (0.942 against 0.126 accuracy on TeleLogs), which suggests
that reasoning structure matters more than model size here. See [Section 5 of the paper notes](docs/paper/AI-ML-or-LLM-RCA.md#5-case-study-performance-evaluation-in-5g-throughput-degradation)
for the full comparison.

## Repository Structure

```text
LLM-enabled-RCA-for-RAN/
├── .github/workflows/ci.yml      # CI: tests and smoke runs
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── llm/default.yaml          # Example LLM configuration
├── docs/
│   ├── architecture.md           # Module-level architecture
│   ├── rca-workflow.md           # End-to-end runtime workflow
│   └── paper/
│       ├── AI-ML-or-LLM-RCA.md   # Full detailed paper content & framework design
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
│       ├── prompts/              # Prompt templates / explanation builders
│       ├── reasoning/            # Candidate root-cause generation & ranking
│       ├── validation/           # Evidence-grounded hypothesis verification
│       └── api/                  # Pipeline entry point & CLI
└── tests/
    ├── fixtures/                 # Sample evidence data
    ├── test_ingestion.py         # Data ingestion
    ├── test_correlation.py       # Correlation across evidence
    ├── test_reasoning.py         # Root cause reasoning
    ├── test_validation.py        # Evidence-grounded verification
    ├── test_cli.py               # Command-line interface
    └── test_pipeline.py          # End-to-end smoke test
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The [CI workflow](.github/workflows/ci.yml) runs the tests and a sample diagnosis
on Python 3.9, 3.12 and 3.15 for every pull request and every push to `main`.

## Documentation

- [Architecture](docs/architecture.md): how each module works
- [RCA workflow](docs/rca-workflow.md): the nine-stage workflow and how it maps to the code
- [Paper notes](docs/paper/AI-ML-or-LLM-RCA.md): motivation, the SEKA-FT framework, results and references
- [Paper (PDF)](docs/paper/AI-ML-or-LLM-RCA.pdf): the original source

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

## License

The code is licensed under the [GNU General Public License v3.0](LICENSE). You may
use, change and share it, including commercially. If you distribute it or a modified
version, you must provide the source code under the same license.

The paper is a separate work by its authors and may be subject to its own copyright
terms.
