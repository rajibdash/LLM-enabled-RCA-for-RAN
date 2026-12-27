# Architecture

This document describes the module-level architecture of the reference
implementation in this repository, which realizes the design proposed in
[`AI-ML-or-LLM-RCA.md`](paper/AI-ML-or-LLM-RCA.md) (itself based on the attached
paper, *"Large Language Models (LLMs) for Telecom Root Cause Analysis (RCA):
A Structured Reasoning Framework for Evidence-Grounded Diagnosis"*).

## Design Principle

LLMs are useful for telecom RCA **only when embedded in a structured,
evidence-grounded reasoning framework**. This repository therefore does not
implement a single prompt-and-respond chatbot; it implements a pipeline of
small, composable stages, each with a narrow responsibility, so that
evidence can be traced end-to-end from raw telemetry to a ranked, verified,
and explainable root-cause decision.

## Module Map

```mermaid
flowchart TD
    subgraph Input
        A1[Alarms / KPIs / Logs]
        A2[Topology / Config / Engineering Params]
        A3[Incident Tickets / Operator Notes]
    end

    A1 --> ING[src/ran_rca/ingestion]
    A2 --> ING
    A3 --> ING

    ING -->|Evidence| COR[src/ran_rca/correlation]
    COR -->|EvidenceGroup| REAS[src/ran_rca/reasoning]
    KB[src/ran_rca/retrieval<br/>KnowledgeBase] --> REAS
    LLM[src/ran_rca/llm<br/>optional model] -.-> REAS
    REAS -->|RootCauseHypothesis list| VAL[src/ran_rca/validation]
    VAL -->|verified & scored| API[src/ran_rca/api<br/>pipeline / CLI]
    PR[src/ran_rca/prompts] -. prompt templates .-> REAS
    PR -. explanations .-> API
    API --> OUT[RCAResult: ranked, explainable diagnosis]
```

### `src/ran_rca/common`

Shared data models used by every other module:

- `Evidence` — a single normalized piece of telemetry (alarm, KPI, log,
  topology/config fact, engineering parameter, or ticket), tagged with an
  `EvidenceType` and an `EvidenceLayer` (physical, MAC/RLC, RRC, transport,
  core, configuration, service).
- `EvidenceGroup` — a time-windowed, entity-scoped collection of evidence
  produced by correlation.
- `RootCauseHypothesis` — a candidate root cause with a score, supporting
  and contradicting evidence, diagnostic `checks`, and a `verified` flag.
- `RCAResult` — the final ranked list of hypotheses for an incident, with an
  `explain()` method producing a human-readable, auditable report.

### `src/ran_rca/ingestion`

Normalizes heterogeneous raw records (dicts from alarms, KPI feeds, logs,
topology/config dumps, tickets, engineering parameters) into `Evidence`
objects with a consistent schema. This is the "Input Layer" from the
design document (Section 7.1): it deliberately tolerates missing/partial
fields by skipping unparsable records rather than failing the whole batch.
`importer.py` first turns CSV tables and 3GPP XML measurement files (TS 32.435) into such
records, using a mapping file from `configs/import/`.

### `src/ran_rca/correlation`

Groups `Evidence` by network entity and time window (`correlate_by_entity`),
works out which entities are connected and why (`find_connections` in `topology.py`), merges related groups (`merge_groups`, e.g. serving + neighbor cells), and
can identify cross-layer evidence groups (`find_cross_layer_groups`) — the
multi-layer correlation emphasized throughout the design document
(Section 7.2) as the key differentiator from isolated symptom analysis.

### `src/ran_rca/retrieval`

A minimal `KnowledgeBase` with keyword- and tag-based search over a small
seed set of domain-knowledge documents (coverage/downtilt, mobility/
handover, scheduling, interference, transport). This stands in for the
retrieval-augmented-generation (RAG) grounding described in Section 3.2,
giving the reasoning engine concrete, citable supporting text for each
hypothesis rather than an unsupported LLM assertion. `load_folder` adds passages from
the user's own text files, and `search` ranks them by keyword (BM25).

### `src/ran_rca/prompts`

Prompt templates that render an `EvidenceGroup` into the canonical,
structured-context format described in Section 4.1 (Bottleneck Snapshot /
UE Global State / Trajectory-Level Events style blocks), plus helpers to
turn a `RootCauseHypothesis` into an explainable narrative. The optional
language model step builds its prompt from the same blocks.

### `src/ran_rca/reasoning`

The `ReasoningEngine`:

1. Runs a small set of deterministic **diagnostic checks** over an
   `EvidenceGroup` (`run_diagnostic_checks`) — e.g. `speed_check`,
   `low_rb_check`, `handover_check`, `distance_check`, `downtilt_check`,
   `interference_check`, `neighbor_check`, `transport_check` — directly mirroring the
   SEKA-FT decision-path-control checks from Section 4.2. `added_checks.py`
   adds 57 more (R1 to R57) that are this project's own. They run only when measured and are left out of the ordered path.
2. Generates one `RootCauseHypothesis` per positive check
   (`generate_hypotheses`), grounding each in supporting knowledge-base
   documents, with a safe fallback "undetermined cause" hypothesis when no
   check fires.
3. Adds causes that are only mentioned in alarm, log or ticket text
   (`find_text_hints`) with a low score. They are never verified.
4. Ranks hypotheses by score, then a language model's choice if there is one, then
   supporting-evidence count (`rank`).

`find_changes` in `changes.py` separately lists sudden changes of a cell's signal quality. They
are shown in the report but create no hypothesis and change no score.

`find_alarms` in `alarms.py` recognizes the O-RAN and 3GPP alarms listed in `alarm_lists.py`. A
serious alarm makes its check fire; all alarms are shown in the report. `add_short_faults` in
`periods.py` runs the checks again on parts of a long incident and adds causes that the average hides.
In the ingestion step, `warn_about_fields` in `fields.py` logs unknown field names and values that
cannot be right.

### `src/ran_rca/llm`

Optional. `LLMReasoningEngine` extends the `ReasoningEngine`: the rules create the
candidates, then a model is asked what stands out in the evidence (`build_findings_prompt`) and
which of the remaining causes fits best (`build_decision_prompt`). `reason_check.py` compares its
findings and its reason with the data. A choice with a reason that fits breaks ties between equally
scored causes but does not change their scores, and a cause without a positive check is never
verified. If the model fails, the rule-based result is used. `ChatClient` sends the
questions to an OpenAI-style chat API using only the standard library. It asks for JSON replies, and
repeats the request without that option if the server refuses it.

`TextSearch` in `text_search.py` is a separate option. It compares ticket sentences with the
examples in `text_examples.py`, using an embedding model, and passes a suggestion to
`find_text_hints`. The engine treats it like a phrase: it is never verified.

### `src/ran_rca/validation`

`verify_hypothesis` / `verify_hypotheses` implement evidence-grounded
verification (Section 7.5): a hypothesis is only marked `verified` if its
backing check actually fired, there is evidence for its declared layer, and
its score survives an ambiguity penalty applied when the checks point to several
faults. Checks that describe the same fault (`SAME_FAULT` in `causes.py`) count once (reflecting the paper's observation that overlapping
RSRP/SINR/neighbor-cell patterns can produce ambiguous cases).

### `src/ran_rca/api`

`run_pipeline(...)` wires ingestion → correlation → reasoning → validation
into a single call, returning an `RCAResult`. `main(...)` exposes this as a
CLI (see `scripts/run_pipeline.sh`) that reads a JSON evidence file and
prints a ranked, explainable diagnosis.

### `src/ran_rca/training`

`build_training_example` turns an evidence group and its correct label into the
paper's input/target format (Fig. 3), and `write_jsonl` saves a set of them.
`variants.py` builds the inputs and answers of the paper's four training variants from labeled
cases, `finetune.py` trains a model on them with LoRA, and `lstm.py` is the baseline without a
language model. `simulate.py` creates cases to try this without TeleLogs. PyTorch is only needed for
`finetune.py` and `lstm.py`, and no other part of the package imports them.

### `src/ran_rca/evaluation`

The measures used in the paper's case study: accuracy, macro-F1, accuracy per
cause, decision-path consistency, 95% confidence intervals, the exact McNemar and
paired permutation tests, and Holm–Bonferroni correction. `benchmark.py` applies accuracy
and macro-F1 to labeled cases, counts false alarms on healthy ones, and is used by the
`rca-evaluate` command. `telelogs.py` turns TeleLogs
questions into such cases.

### Live feeds

`LiveMonitor` in `api/live.py` keeps the latest time window and the settings in force for
each entity, and returns a result only when the causes change or a new sudden change is seen. `follow` reads lines in a
separate thread and decides when to run it. The command uses both with `--follow`.

### Incidents and settings

`run_incidents` diagnoses each entity and time window separately and is what the
command uses. `run_pipeline` combines all records into one incident. `load_config`
reads thresholds, scoring, the time window and extra knowledge from a YAML file such
as `configs/pipeline.yaml`.

## Human-in-the-Loop

Nothing in this pipeline takes autonomous remediation action. The final
`RCAResult.explain()` output is designed to be reviewed by a network
operator, who confirms or corrects the diagnosis before any remediation —
consistent with Section 7.7 of the design document.
