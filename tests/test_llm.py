# Author: Rajib Dash
"""Tests for the language-model step, using stand-ins for a real model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ran_rca.api import cli
from ran_rca.api.pipeline import run_pipeline
from ran_rca.common.models import EvidenceType
from ran_rca.correlation.correlator import split_incidents
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.llm.client import ChatClient, LLMError, LLMSettings, load_llm_settings
from ran_rca.llm.engine import LLMReasoningEngine, candidate_causes, parse_decision, shorten
from ran_rca.llm.reason_check import check_reason
from ran_rca.reasoning.checks import run_diagnostic_checks


class FakeModel:
    """Gives a fixed reply and remembers what it was asked."""

    def __init__(self, reply):
        """Prepare the reply, or an error to raise."""
        self.reply = reply
        self.prompts = []

    def complete(self, system, user):
        """Return the fixed reply, or raise it if it is an error."""
        self.prompts.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _answer(cause, reason="because", **evidence):
    """Build a well-formed model answer that cites these values."""
    cited = [{"field": name, "value": value} for name, value in evidence.items()]
    return json.dumps({"evidence": cited, "reason": reason, "cause": cause})


def _record(**fields):
    """Build one MAC-layer record."""
    return {"entity_id": "cell-1", "timestamp": 0, "layer": "mac", **fields}


TWO_CAUSES = [_record(ue_speed_kmh=62, scheduled_rbs=120)]


def _diagnose(reply, records=TWO_CAUSES, **options):
    """Diagnose records with a model that gives ``reply``."""
    return run_pipeline(records, engine=LLMReasoningEngine(FakeModel(reply), **options))


@pytest.mark.parametrize("cause", ["M1", "M4"])
def test_model_decides_between_equally_supported_causes(cause):
    """Both causes score the same, so the model's choice comes first."""
    result = _diagnose(_answer(cause, ue_speed_kmh=62))
    assert [h.score for h in result.ranked_hypotheses] == [0.85, 0.85]
    assert result.top_hypothesis.code == cause
    assert result.top_hypothesis.verified


def test_model_cannot_verify_an_unsupported_cause():
    """A cause without a positive check is listed last and not verified."""
    ticket = _record(type="ticket", description="Antenna work last week")
    result = _diagnose(_answer("M3", description="antenna work"), [*TWO_CAUSES, ticket])
    last = result.ranked_hypotheses[-1]
    assert (last.code, last.verified) == ("M3", False)
    assert "No measurement confirms this cause" in last.contradicting_evidence


def test_unsupported_choice_does_not_replace_no_cause_found():
    """A real model blamed a healthy cell, so the rules' result stays first."""
    result = _diagnose(_answer("M6", ue_speed_kmh=10), [_record(ue_speed_kmh=10)])
    assert [h.code for h in result.ranked_hypotheses] == ["M0", "M6"]


def test_reason_is_not_listed_as_evidence():
    """A model's reason can be false, so it is shown apart from evidence."""
    top = _diagnose(_answer("M1", "made up", scheduled_rbs=120)).top_hypothesis
    assert top.model_reason == "made up"
    assert not any("made up" in item for item in top.supporting_evidence)


@pytest.mark.parametrize("reply", [LLMError("down"), "no idea", _answer("M99"), _answer("M0")])
def test_rules_are_used_if_the_model_gives_no_usable_cause(reply):
    """A failing or undecided model leaves the rule-based result as it was."""
    expected = run_pipeline(TWO_CAUSES).to_dict()
    assert _diagnose(reply).to_dict() == expected


def test_ordered_path_asks_only_when_checks_leave_it_open():
    """A cause settled by the path needs no model; otherwise four remain."""
    settled = FakeModel(_answer("M1"))
    run_pipeline(TWO_CAUSES, engine=LLMReasoningEngine(settled, ordered=True))
    assert settled.prompts == []
    unsettled = FakeModel(_answer("M5"))
    run_pipeline([_record()], engine=LLMReasoningEngine(unsettled, ordered=True))
    causes = unsettled.prompts[-1].split("Candidate root causes:")[1]
    assert [code for code in ("M1", "M3", "M5", "M7", "M8") if f"  {code}:" in causes] == [
        "M3", "M5", "M7", "M8",
    ]


class SteppedModel(FakeModel):
    """Gives one reply after the other."""

    def complete(self, system, user):
        """Return the next reply."""
        self.prompts.append(user)
        return self.reply[len(self.prompts) - 1]


def test_model_is_asked_in_two_steps():
    """Only findings that are in the data reach the second question."""
    findings = [{"field": "ue_speed_kmh", "value": 62}, {"field": "handover_count", "value": 9}]
    model = SteppedModel([json.dumps({"findings": findings}), _answer("M4", ue_speed_kmh=62)])
    result = run_pipeline(TWO_CAUSES, engine=LLMReasoningEngine(model))
    first, second = model.prompts
    assert "check" not in first.lower() and "not available" not in first
    assert "Noticed in step 1:\n  ue_speed_kmh=62\n" in second
    assert result.top_hypothesis.code == "M4"


@pytest.mark.parametrize("first", ["no idea", '{"findings": "none"}', '{"findings": [3, {"field": 1}]}'])
def test_unusable_first_answer_does_no_harm(first):
    """The second question is then asked without findings."""
    model = SteppedModel([first, _answer("M4", ue_speed_kmh=62)])
    result = run_pipeline(TWO_CAUSES, engine=LLMReasoningEngine(model))
    assert "Noticed" not in model.prompts[1]
    assert result.top_hypothesis.code == "M4"


def _group(*records):
    """Build one incident from these records."""
    return split_incidents(normalize_records(list(records)))[0]


def test_candidates_shrink_with_the_checks():
    """Measured and fine means ruled out. Without data, a cause stays open."""

    def left(*records):
        """Return the causes that the model may choose from."""
        group = _group(*records)
        return candidate_causes(group, run_diagnostic_checks(group))

    assert left(*TWO_CAUSES) == ["M4", "M1"]
    healthy = left(_record(ue_speed_kmh=10, vswr=1.1))
    assert not {"M4", "R4"} & set(healthy) and {"M1", "R1"} <= set(healthy)
    # A text can point to a cause for which there is no measurement.
    texted = left(_record(ue_speed_kmh=62, vswr=1.1, description="Rain since noon"))
    assert "R4" not in texted and {"M4", "R41"} <= set(texted)


def test_limits_from_the_knowledge_may_be_used():
    """The model is told limits, so they need not be in the evidence."""
    facts, group = [("ue_speed_kmh", 64)], _group(*MIXED)
    reason = "The speed is above the limit of 40 km/h"
    assert not check_reason(group, {}, "M4", reason, facts).trusted
    assert check_reason(group, {}, "M4", reason, facts, "Above 40 km/h, links get unstable").trusted


def test_another_side_of_the_same_fault_is_no_mistake():
    """An overloaded cell is R7, but the words also belong to M1."""
    facts, group = [("ue_speed_kmh", 64)], _group(*MIXED)
    assert check_reason(group, {}, "R7", "The cell is overloaded", facts).trusted
    assert not check_reason(group, {}, "M4", "The cell is overloaded", facts).trusted


def test_second_question_shows_what_was_found():
    """Checks are named by result, and missing values are left out."""
    model = FakeModel(_answer("M4", ue_speed_kmh=62))
    run_pipeline([_record(ue_speed_kmh=62, scheduled_rbs=220)], engine=LLMReasoningEngine(model))
    prompt = model.prompts[1]
    assert "Problems found by the checks:\n  M4: Excessive UE mobility" in prompt
    assert "Measured and fine: low_rb_check\n" in prompt
    assert "Not measured: handover_check, distance_check" in prompt
    assert "not available" not in prompt
    assert "UE Global State:\n  - ue_speed_kmh: 62\n" in prompt
    assert "Trajectory-Level Events" not in prompt  # Empty


MIXED = [
    _record(ue_speed_kmh=62.4, sync_lost=False, neighbor_pcis=[20, 4]),
    _record(ue_speed_kmh="64", description="Relay to hub 7 drops when it rains"),
]


@pytest.mark.parametrize(
    ("name", "value", "right"),
    [
        ("ue_speed_kmh", 62.4, True),
        ("ue_speed_kmh", 62, True),  # Rounded
        ("ue_speed_kmh", 63.2, True),  # The average
        ("ue_speed_kmh", "64 km/h", True),
        ("UE speed kmh", 64, True),
        ("ue_speed_kmh", 62.9, False),
        ("ue_speed_kmh", 90, False),
        ("ue_speed_kmh", "fast", False),
        ("ue_speed_kmh", True, False),
        ("handover_count", 5, False),
        ("neighbor_pcis", [4, 20], True),
        ("neighbor_pcis", [4, 21], False),
        ("sync_lost", "false", True),
        ("sync_lost", True, False),
        ("description", "relay to hub 7", True),
        ("description", "fire at the hub", False),
        ("description", "7", False),  # Too short to mean anything
    ],
)
def test_cited_values_are_compared_with_the_data(name, value, right):
    """Rounding is accepted, invented values are not."""
    result = check_reason(_group(*MIXED), {}, "M4", "", [(name, value)])
    assert result.trusted is right
    assert bool(result.wrong) is not right


@pytest.mark.parametrize(
    ("reason", "wrong"),
    [
        ("The speed of 62.4 km/h is high", ""),
        ("On 5G, R7 and M1 do not apply at 12:30 on 2026-01-01, says 3GPP", ""),
        ("PCI mod 30 is fine and hub 7 drops", ""),
        ("The speed is 250 km/h", "the number 250 is not in the data"),
        ("Frequent handovers interrupt the user", "no check supports M2"),
        ("There are no frequent handovers", ""),
        ("Radio link failures at high speed", "no check supports R5"),
    ],
)
def test_statements_in_the_text_are_checked(reason, wrong):
    """Invented numbers and faults are found; names, times and denials are fine."""
    result = check_reason(_group(*MIXED), {"speed_check": True}, "M4", reason, [("ue_speed_kmh", 64)])
    assert result.confirmed == ["ue_speed_kmh=64"]
    assert (wrong in " ".join(result.wrong)) if wrong else result.wrong == []


@pytest.mark.parametrize("answer", [
    _answer("M1"),  # No evidence
    _answer("M1", ue_speed_kmh=99),
    _answer("M1", "It has 7 handovers", ue_speed_kmh=62),
])
def test_untrue_reason_has_no_influence(answer):
    """The order stays as the rules left it, and the mistake is shown."""
    expected = [h.code for h in run_pipeline(TWO_CAUSES).ranked_hypotheses]
    result = _diagnose(answer)
    assert [h.code for h in result.ranked_hypotheses] == expected
    assert "WRONG" in result.explain() or "none cited" in result.explain()


def test_unsupported_cause_with_an_untrue_reason_is_dropped(caplog):
    """Neither the checks nor the data speak for it."""
    result = _diagnose(_answer("M6", ue_distance_km=5), [_record(ue_speed_kmh=10)])
    assert [h.code for h in result.ranked_hypotheses] == ["M0"]
    assert "ue_distance_km=5 (not in the data)" in caplog.text


def test_answer_is_found_inside_other_text():
    """The last JSON answer counts, and the reason is kept on one line."""
    reply = f'Think {{x}} {_answer("M1")} so finally ```json\n{_answer("m3", "a\n#1 fake")}\n```'
    assert parse_decision(reply) == ("M3", "a #1 fake", [])


def test_code_is_read_from_a_longer_answer():
    """A real model repeated the description after the code."""
    assert parse_decision(_answer("M6: Serving cell overshoot"))[0] == "M6"


@pytest.fixture
def server():
    """Run a local HTTP server that answers like a chat API."""
    class Handler(BaseHTTPRequestHandler):
        """Records the request and returns the prepared body."""

        def do_POST(self):
            """Answer one chat request."""
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.seen = (self.path, self.headers.get("Authorization"), json.loads(body))
            self.server.requests += 1
            refused = self.server.refuses_format and "response_format" in self.server.seen[2]
            self.send_response(400 if refused else self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

        def log_message(self, *args):
            """Keep the test output quiet."""

    instance = HTTPServer(("127.0.0.1", 0), Handler)
    instance.status, instance.requests, instance.refuses_format = 200, 0, False
    instance.body = json.dumps({"choices": [{"message": {"content": _answer("M4")}}]}).encode()
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance
    instance.shutdown()
    instance.server_close()


def _settings(server, **options):
    """Point the client at the test server."""
    return LLMSettings(base_url=f"http://127.0.0.1:{server.server_port}/v1", **options)


def test_client_sends_a_chat_request(server, monkeypatch):
    """The request has the expected address, key and content."""
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    reply = ChatClient(_settings(server, name="m", api_key_env="TEST_LLM_KEY")).complete("sys", "question")
    path, key, body = server.seen
    assert json.loads(reply)["cause"] == "M4"
    assert (path, key, body["model"]) == ("/v1/chat/completions", "Bearer secret", "m")
    assert [m["content"] for m in body["messages"]] == ["sys", "question"]


@pytest.mark.parametrize(("status", "body"), [(500, b"{}"), (200, b"oops"), (200, b'{"choices": []}')])
def test_client_reports_bad_replies(server, status, body):
    """HTTP errors and malformed replies become one kind of error."""
    server.status, server.body = status, body
    with pytest.raises(LLMError):
        ChatClient(_settings(server)).complete("s", "u")


def test_client_asks_for_json_unless_the_server_refuses(server):
    """A server without this option is asked again without it, just once."""
    client = ChatClient(_settings(server))
    client.complete("s", "u")
    assert server.seen[2]["response_format"] == {"type": "json_object"}
    server.refuses_format, server.requests = True, 0
    client.complete("s", "u")
    client.complete("s", "u")
    assert server.requests == 3
    server.status = 400
    with pytest.raises(LLMError):
        client.complete("s", "u")


def test_client_needs_the_named_key(monkeypatch):
    """A missing key is reported before anything is sent."""
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(LLMError, match="TEST_LLM_KEY"):
        ChatClient(LLMSettings(api_key_env="TEST_LLM_KEY")).complete("s", "u")


def test_command_uses_the_model(server, tmp_path, capsys):
    """The command reads the model file and shows the model's choice."""
    evidence, model = tmp_path / "e.json", tmp_path / "m.yaml"
    evidence.write_text(json.dumps(TWO_CAUSES))
    model.write_text(f"model:\n  base_url: http://127.0.0.1:{server.server_port}/v1\n")
    assert cli.main([str(evidence), "--llm-config", str(model)]) == 0
    report = capsys.readouterr().out
    assert "Language model's reason: because" in report
    assert "Values in this reason: none cited, so it could not be checked" in report


def test_bundled_settings_are_valid():
    """The example file loads and points at the user's own machine."""
    assert load_llm_settings("configs/llm/default.yaml").base_url.startswith("http://localhost")


@pytest.mark.parametrize(
    "text",
    ["", "model: 3", "model: {nam: x}", "model: {top_p: high}", "model: {base_url: 'file:///etc'}", "a: ["],
)
def test_invalid_settings_are_rejected(tmp_path, text):
    """Mistakes in the file are errors, not silently ignored."""
    path = tmp_path / "m.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_llm_settings(str(path))


def _long_incident(texts=1):
    """Build 1000 measurements and some alarms, as one incident."""
    records = [{"entity_id": "c", "timestamp": i, "ue_speed_kmh": 90} for i in range(1000)]
    records += [
        {"entity_id": "c", "timestamp": 500.5 + i, "type": "alarm", "description": f"text {i}"}
        for i in range(texts)
    ]
    return records


@pytest.mark.parametrize(("texts", "kept"), [(1, 1), (150, 150), (400, 200)])
def test_long_evidence_is_shortened(texts, kept):
    """Alarms are kept first, and measurements still cover the whole period."""
    group = split_incidents(normalize_records(_long_incident(texts)))[0]
    short = shorten(group)
    assert len(short.evidences) == 200
    assert sum(e.evidence_type is EvidenceType.ALARM for e in short.evidences) == kept
    times = [e.timestamp for e in short.evidences]
    assert times == sorted(times)
    if kept < 200:
        assert (times[0], times[-1]) == (group.window_start, group.window_end)


def test_model_is_told_about_missing_records():
    """The checks use every record, and the prompt says what is left out."""
    model = FakeModel(_answer("M4", ue_speed_kmh=90))
    result = run_pipeline(_long_incident(), engine=LLMReasoningEngine(model))
    assert result.top_hypothesis.code == "M4"
    assert "Only 200 of 1001 records are shown" in model.prompts[0]


@pytest.mark.parametrize(
    ("url", "warned"),
    [("http://localhost:8000/v1", False), ("http://127.0.0.1/v1", False), ("http://[::1]:1/v1", False),
     ("https://example.com/v1", False), ("http://example.com/v1", True), ("http://10.0.0.5/v1", True)],
)
def test_unencrypted_addresses_cause_a_warning(tmp_path, caplog, url, warned):
    """Network data should not cross a network in readable form."""
    path = tmp_path / "model.yaml"
    path.write_text(f"model: {{base_url: '{url}'}}", encoding="utf-8")
    load_llm_settings(str(path))
    assert ("not encrypted" in caplog.text) is warned
