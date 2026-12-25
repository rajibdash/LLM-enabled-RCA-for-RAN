# LLM-enabled-RCA-for-RAN

Structured, evidence-grounded LLM-enabled Root Cause Analysis (RCA) for telecom
RAN/5G/6G networks — a reference implementation inspired by the paper *"Large
Language Models (LLMs) for Telecom Root Cause Analysis (RCA): A Structured
Reasoning Framework for Evidence-Grounded Diagnosis"* (accepted by IEEE
Wireless Communications Magazine).

> **Core message:** LLMs are valuable for telecom RCA only when embedded in a
> structured, evidence-grounded reasoning pipeline — not as a free-form
> chatbot. See [`docs/paper/AI-ML-or-LLM-RCA.md`](docs/paper/AI-ML-or-LLM-RCA.md) for the full
> paper content (abstract, motivation, challenges, the SEKA-FT framework,
> experimental results on TeleLogs/TelecomTS, and design details).

## Repository Structure

```text
LLM-enabled-RCA-for-RAN/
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

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the sample pipeline
./scripts/run_pipeline.sh

# Or run against your own evidence file
./scripts/run_pipeline.sh path/to/evidence.json --incident-id my-incident

# Run the test suite
pip install pytest
pytest
```

Programmatic usage (after `pip install -e .`, which also installs the
`rca-pipeline` command):

```python
from ran_rca.api.cli import run_pipeline

result = run_pipeline(raw_records, incident_id="incident-123")
print(result.explain())
```

## Documentation

- [`docs/paper/AI-ML-or-LLM-RCA.md`](docs/paper/AI-ML-or-LLM-RCA.md) — full paper content: abstract,
  motivation, challenges, LLM-enabled technique progression (CoT → RAG →
  Agentic → RLVR), the SEKA-FT framework, TeleLogs/TelecomTS experimental
  results, architecture & reasoning-flow diagrams, and conclusion.
- [`docs/architecture.md`](docs/architecture.md) — module-by-module
  architecture of this repository's reference implementation.
- [`docs/rca-workflow.md`](docs/rca-workflow.md) — the nine-stage end-to-end
  RCA workflow and how it maps onto the code.

## License

See [`LICENSE`](LICENSE).
