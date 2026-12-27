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
from ran_rca.llm.engine import LLMReasoningEngine, parse_decision, shorten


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


def _answer(cause, reason="because"):
    """Build a well-formed model answer."""
    return json.dumps({"cause": cause, "reason": reason})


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
    result = _diagnose(_answer(cause))
    assert [h.score for h in result.ranked_hypotheses] == [0.85, 0.85]
    assert result.top_hypothesis.code == cause
    assert result.top_hypothesis.verified


def test_model_cannot_verify_an_unsupported_cause():
    """A cause without a positive check is listed last and not verified."""
    result = _diagnose(_answer("M3"))
    last = result.ranked_hypotheses[-1]
    assert (last.code, last.verified) == ("M3", False)
    assert "No measurement confirms this cause" in last.contradicting_evidence


def test_unsupported_choice_does_not_replace_no_cause_found():
    """A real model blamed a healthy cell, so the rules' result stays first."""
    result = _diagnose(_answer("M6"), [_record(ue_speed_kmh=10)])
    assert [h.code for h in result.ranked_hypotheses] == ["M0", "M6"]


def test_reason_is_not_listed_as_evidence():
    """A model's reason can be false, so it is shown apart from evidence."""
    top = _diagnose(_answer("M1", "made up")).top_hypothesis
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
    causes = unsettled.prompts[0].split("Candidate root causes:")[1]
    assert [code for code in ("M1", "M3", "M5", "M7", "M8") if f"  {code}:" in causes] == [
        "M3", "M5", "M7", "M8",
    ]


def test_answer_is_found_inside_other_text():
    """The last JSON answer counts, and the reason is kept on one line."""
    reply = f'Think {{x}} {_answer("M1")} so finally ```json\n{_answer("m3", "a\n#1 fake")}\n```'
    assert parse_decision(reply) == ("M3", "a #1 fake")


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
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

        def log_message(self, *args):
            """Keep the test output quiet."""

    instance = HTTPServer(("127.0.0.1", 0), Handler)
    instance.status = 200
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
    assert "Language model's reason (not checked): because" in capsys.readouterr().out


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
    model = FakeModel('{"cause": "M4"}')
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
