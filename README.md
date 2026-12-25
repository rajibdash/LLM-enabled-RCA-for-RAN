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

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Input Format](#input-format)
- [Diagnostic Checks](#diagnostic-checks)
- [Paper Results](#paper-results)
- [Repository Structure](#repository-structure)
- [Development](#development)
- [Documentation](#documentation)
- [License](#license)

## Overview

The pipeline turns raw telemetry (alarms, KPIs, logs, configuration, tickets)
into a ranked list of root causes. Each cause comes with the checks and
supporting knowledge behind it, so an operator can audit the diagnosis before
acting on it.

**Current scope:** the reasoning step is a deterministic, rule-based engine that
follows the paper's decision-path design. It does not call an LLM or include the
paper's fine-tuned model. The [prompt templates](src/ran_rca/prompts/templates.py)
and [example LLM configuration](configs/llm/default.yaml) are starting points for
connecting one; the pipeline does not load the configuration file yet.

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
| Ingestion | [`ingestion`](src/ran_rca/ingestion/) | Normalizes mixed records into a common `Evidence` format |
| Correlation | [`correlation`](src/ran_rca/correlation/) | Groups evidence by network entity and time window |
| Retrieval | [`retrieval`](src/ran_rca/retrieval/) | Supplies domain knowledge that supports each candidate |
| Reasoning | [`reasoning`](src/ran_rca/reasoning/) | Runs diagnostic checks, then generates and ranks candidate causes |
| Validation | [`validation`](src/ran_rca/validation/) | Verifies candidates against the evidence and penalizes ambiguity |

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
```

## Input Format

The input is a JSON list of records, or an object with a `records` list. See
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
a logged warning.

## Diagnostic Checks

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

## Paper Results

These figures are reported in the paper for its fine-tuned model, SEKA-FT
(Structured Evidence- and Knowledge-Aligned Fine-Tuning, based on
Qwen2.5-1.5B-Instruct). They were not produced by the code in this repository.

| Dataset | SEKA-FT accuracy | SEKA-FT macro-F1 | Best baseline accuracy |
|---|---|---|---|
| TeleLogs | **0.942 ± 0.006** | **0.937 ± 0.007** | 0.256 ± 0.018 |
| TelecomTS | **0.647 ± 0.004** | **0.615 ± 0.005** | 0.132 ± 0.009 |

The best baseline on both datasets is supervised fine-tuning with structured
input. See [Section 5 of the paper notes](docs/paper/AI-ML-or-LLM-RCA.md#5-case-study-performance-evaluation-in-5g-throughput-degradation)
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

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
