# Author: Rajib Dash
"""Tests for finding causes by meaning, with a stand-in for the model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ran_rca.api import cli
from ran_rca.api.pipeline import run_pipeline
from ran_rca.llm.client import EmbeddingClient, LLMError, LLMSettings
from ran_rca.llm.text_examples import EXAMPLES, NO_FAULT
from ran_rca.llm.text_search import SearchLimits, TextSearch, load_text_search
from ran_rca.reasoning.causes import CHECK_TO_CAUSE
from ran_rca.reasoning.engine import ReasoningEngine

RAIN = "The microwave link fails when it rains"
INVOICE = "The customer asks about the invoice"


class FakeEmbedder:
    """Counts words, so texts with the same words are similar."""

    def __init__(self, error=None):
        """Prepare an error to raise instead of answering, if any."""
        self.error = error
        self.asked = []
        self.words = {}

    def embed(self, texts):
        """Return the word counts of each text as a vector."""
        if self.error:
            raise self.error
        self.asked += texts
        vectors = []
        for text in texts:
            vector = [0.0] * 2000
            for word in text.lower().split():
                vector[self.words.setdefault(word, len(self.words))] += 1
            vectors.append(vector)
        return vectors


def _diagnose(search, text, **fields):
    """Diagnose one ticket and return the top candidate."""
    engine = ReasoningEngine(ordered=fields.pop("ordered", False))
    engine.text_search = search
    record = {"entity_id": "c", "timestamp": 0, "type": "ticket", "description": text, **fields}
    return run_pipeline([record], engine=engine).top_hypothesis


def test_examples_belong_to_known_causes():
    """Every example must lead to a check. M8 is no cause, so it has none."""
    codes = {cause[0] for cause in CHECK_TO_CAUSE.values()} | {NO_FAULT}
    assert set(EXAMPLES) <= codes
    texts = [text for items in EXAMPLES.values() for text in items]
    assert len(texts) == len(set(texts))


def test_similar_text_suggests_a_cause_but_never_verifies_it():
    """Text shows where to look; only a measurement can confirm."""
    top = _diagnose(TextSearch(FakeEmbedder()), RAIN + " today")
    assert (top.code, top.score, top.verified) == ("R41", 0.1, False)
    assert "similar in meaning to" in top.supporting_evidence[0]


def test_measurement_and_text_support_each_other():
    """The text is quoted next to the measured cause."""
    top = _diagnose(
        TextSearch(FakeEmbedder()), RAIN, microwave_rx_dbm=-60, microwave_normal_rx_dbm=-40, layer="transport"
    )
    assert top.code == "R41" and top.verified
    assert any("similar in meaning" in item for item in top.supporting_evidence)


@pytest.mark.parametrize("text", [INVOICE, "Completely unrelated words here", "", "   "])
def test_other_text_suggests_nothing(text):
    """Harmless and unknown texts give no cause."""
    assert _diagnose(TextSearch(FakeEmbedder()), text).code == "M0"


def test_two_equally_close_causes_suggest_nothing():
    """A tie must not be decided by chance."""
    search = TextSearch(FakeEmbedder(), {"R4": ["same words"], "R10": ["same words"]})
    assert search.find("same words") is None
    assert TextSearch(FakeEmbedder(), {"R4": ["same words"]}).find("same words")[0] == "vswr_check"


@pytest.mark.parametrize(("text", "code"), [("No sign of PCI collision", "M0"), ("PCI collision seen", "M5")])
def test_known_phrases_are_left_to_the_phrase_search(text, code):
    """Only the phrase search notices that a phrase is denied."""
    embedder = FakeEmbedder()
    assert _diagnose(TextSearch(embedder), text).code == code
    assert embedder.asked == []


def test_ordered_path_does_not_ask():
    """The paper's path uses measurements only."""
    embedder = FakeEmbedder()
    assert _diagnose(TextSearch(embedder), RAIN, ordered=True).code == "M0"
    assert embedder.asked == []


def test_own_examples_are_used():
    """Solved tickets of the operator extend the built-in sentences."""
    text = "Kunden ser snurrande hjul"
    assert TextSearch(FakeEmbedder()).find(text) is None
    assert TextSearch(FakeEmbedder(), {"R7": [text]}).find(text)[0] == "load_check"


def test_same_text_is_sent_once():
    """A live feed diagnoses the same ticket many times."""
    embedder = FakeEmbedder()
    search = TextSearch(embedder)
    assert search.find(RAIN) == search.find(f"  {RAIN} ")
    assert embedder.asked[-1] == RAIN and embedder.asked.count(RAIN) == 2  # Once as an example.


def test_failure_falls_back_to_phrases(caplog, monkeypatch):
    """A missing server must not stop or slow down every diagnosis."""
    clock = [100.0]
    monkeypatch.setattr("ran_rca.llm.text_search.time.monotonic", lambda: clock[0])
    embedder = FakeEmbedder(LLMError("no server"))
    search = TextSearch(embedder)
    assert search.find(RAIN) is None
    embedder.error = None
    assert search.find(RAIN) is None and embedder.asked == []
    clock[0] += 61
    assert search.find(RAIN)[0] == "microwave_check"
    assert caplog.text.count("phrases only") == 1


@pytest.mark.parametrize("vectors", [[], [[0.0, 0.0]], [[float("nan")]]])
def test_unusable_vectors_are_refused(vectors, monkeypatch):
    """Bad numbers must not lead to a made-up match."""
    embedder = FakeEmbedder()
    monkeypatch.setattr(embedder, "embed", lambda texts: vectors)
    assert TextSearch(embedder).find(RAIN) is None


@pytest.fixture
def server():
    """Run a local server that answers like an embedding model, in reverse order."""
    model = FakeEmbedder()

    class Handler(BaseHTTPRequestHandler):
        """Answers each request with word-count vectors."""

        def do_POST(self):
            """Reply to one request."""
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = [{"index": i, "embedding": v} for i, v in enumerate(model.embed(body["input"]))]
            reply = json.dumps({"data": data[::-1]}).encode()
            self.send_response(200 if self.path == "/v1/embeddings" else 404)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            """Keep the test output clean."""

    instance = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{instance.server_port}/v1"
    instance.shutdown()
    instance.server_close()


def test_command_uses_the_server(server, tmp_path, capsys):
    """The whole way from a settings file to the report."""
    evidence, config = tmp_path / "e.json", tmp_path / "text.yaml"
    record = {"entity_id": "c", "timestamp": 0, "type": "ticket", "description": "Vandals bent the mast"}
    evidence.write_text(json.dumps([record]), encoding="utf-8")
    text = f"model: {{name: x, base_url: '{server}'}}\nexamples: {{R33: [Vandals bent the mast]}}\n"
    config.write_text(text, encoding="utf-8")
    assert cli.main([str(evidence), "--text-config", str(config)]) == 0
    assert "Root cause candidate R33" in capsys.readouterr().out


def test_client_reports_a_missing_server():
    """The caller gets one kind of error for every failure."""
    with pytest.raises(LLMError):
        EmbeddingClient(LLMSettings(base_url="http://127.0.0.1:9", timeout_seconds=2)).embed(["x"])


def test_bundled_settings_match_the_defaults():
    """The file documents the values that the code uses."""
    search = load_text_search("configs/llm/text-search.yaml")
    assert search.limits == SearchLimits()


@pytest.mark.parametrize(
    "text",
    ["limits: {min_lead: 2}", "limits: {x: 1}", "limits: [1]", "examples: [a]", "examples: {R4: a}",
     "examples: {X9: [a]}", "examples: {R4: ['']}", "other: 1"],
)
def test_invalid_settings_are_rejected(tmp_path, text):
    """Typing mistakes are reported instead of ignored."""
    path = tmp_path / "bad.yaml"
    path.write_text(f"model: {{name: x}}\n{text}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_text_search(str(path))


@pytest.mark.parametrize(
    ("text", "found"),
    [("The site is flooded", True), ("The site is not flooded", False), ("The site isn't flooded", False),
     ("The fan has stopped and the temperature is rising", True),
     ("The fan has stopped and the temperature is normal", False),
     ("There are no alarms but no traffic since last night", True)],
)
def test_denials_and_all_clear_suggest_nothing(text, found):
    """The model itself hardly sees the difference."""
    assert (TextSearch(FakeEmbedder()).find(text) is not None) is found


def test_long_ticket_is_searched_sentence_by_sentence():
    """One telling sentence is enough, also next to a denial elsewhere."""
    text = "Hello team. The restart on Monday did not help the customer at all.\nThe site is flooded. Regards"
    assert TextSearch(FakeEmbedder()).find(text)[0] == "site_check"
