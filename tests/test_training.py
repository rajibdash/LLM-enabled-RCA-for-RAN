# Author: Rajib Dash
"""Tests for simulated cases, the training variants and the training itself."""
import json
import random
import subprocess
import sys

import pytest

from ran_rca.api.pipeline import run_pipeline
from ran_rca.evaluation.benchmark import LabeledCase
from ran_rca.training.simulate import CAUSES, simulate_case, simulate_cases
from ran_rca.training.variants import VARIANTS, build_example, build_examples, read_answer


def _cases(count, seed=0):
    """Return simulated cases in the form that evaluation uses."""
    return [LabeledCase(c["id"], c["label"], c["records"]) for c in simulate_cases(count, seed)]


@pytest.mark.parametrize("cause", [cause for cause in CAUSES if cause != "R25"])
def test_simulated_cases_break_only_their_own_rule(cause):
    """The rules must find the cause, and nothing else that is a root cause."""
    rng = random.Random(3)
    for _ in range(20):
        result = run_pipeline(simulate_case(cause, rng)["records"])
        assert result.top_hypothesis.code == cause


def test_simulation_is_repeatable_and_balanced():
    """The same seed gives the same cases, with each cause equally often."""
    cases = simulate_cases(16, seed=5)
    assert cases == simulate_cases(16, seed=5) != simulate_cases(16, seed=6)
    assert sorted(case["label"] for case in cases) == sorted([*CAUSES, *CAUSES])
    with pytest.raises(ValueError):
        simulate_case("R4", random.Random(0))


def test_variants_differ_in_input_and_answer():
    """Two variants get evidence blocks, and two learn an explanation."""
    case = _cases(1)[0]
    built = {name: build_example(case, name) for name in VARIANTS}
    for name, example in built.items():
        assert ("Bottleneck Snapshot" in example.question) is (name in ("structured", "seka"))
        assert ("[Step 1]" in example.answer) is (name in ("explanation", "seka"))
        assert read_answer(example.answer)[0] == case.label
        assert case.case_id not in example.answer
    assert read_answer(built["seka"].answer)[1] == built["seka"].checks
    with pytest.raises(ValueError):
        build_example(case, "other")


def test_structured_input_summarizes_the_whole_test():
    """The slowest moment, with the highest speed and the average blocks."""
    records = [
        {"entity_id": "a", "timestamp": 0, "downlink_throughput_mbps": 500, "ue_speed_kmh": 80,
         "scheduled_rbs": 100, "serving_pci": 1},
        {"entity_id": "b", "timestamp": 1, "downlink_throughput_mbps": 100, "ue_speed_kmh": 10,
         "scheduled_rbs": 200, "serving_pci": 2},
    ]
    question = build_example(LabeledCase("x", "M4", records), "seka").question
    lines = "serving_pci: 2\n", "throughput_mbps: 100\n", "ue_speed_kmh: 80", "scheduled_rbs: 150"
    for line in lines:
        assert line in question
    with pytest.raises(ValueError):
        build_example(LabeledCase("empty", "M4", []), "seka")


@pytest.mark.parametrize(
    ("text", "cause"),
    [("Final decision: M3", "M3"), ("final decision: **r25**", "R25"), ("M3", "M0"), ("", "M0"),
     ("Final decision: M1. No. Final decision: M2", "M2")],
)
def test_answers_are_read(text, cause):
    """An answer without a decision counts as none, not as a guess."""
    assert read_answer(text)[0] == cause


class Letters:
    """A tokenizer that uses one token per character, so nothing is downloaded."""

    eos_token_id = 0
    chat_template = None

    def encode(self, text, add_special_tokens=True):
        """Return character numbers below 128."""
        return [min(ord(letter), 127) for letter in text]

    def decode(self, tokens, skip_special_tokens=True):
        """Return the text of character numbers."""
        return "".join(chr(int(token)) for token in tokens if token)


@pytest.fixture
def tiny_model():
    """Create a tiny untrained model of the same kind as the paper's."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
    ))


def test_training_changes_only_the_last_blocks(tiny_model):
    """The loss falls, and LoRA is only added where the paper adds it."""
    from ran_rca.training.finetune import TrainingSettings, answer, train

    losses = []
    settings = TrainingSettings(epochs=4, learning_rate=1e-2, max_tokens=300, trained_blocks=2)
    examples = build_examples(_cases(4), "seka")
    model = train(tiny_model, Letters(), examples, settings, lambda epoch, loss: losses.append(loss))
    assert len(losses) == 4 and losses[-1] < losses[0]
    trained = [name for name, value in model.named_parameters() if value.requires_grad]
    assert trained and all("lora" in name for name in trained)
    assert {name.split(".layers.")[1][0] for name in trained} == {"1", "2"}
    assert isinstance(answer(model, Letters(), "Why?", new_tokens=3), str)
    with pytest.raises(ValueError):
        train(tiny_model, Letters(), [], settings)


def test_only_the_answer_is_learned():
    """The question is hidden from the loss, and a long one is cut."""
    pytest.importorskip("torch")
    from ran_rca.training.finetune import encode_example

    example = build_examples(_cases(1), "vanilla")[0]
    tokens, labels = encode_example(Letters(), example, 100)
    learned = [label for label in labels if label != -100]
    assert len(tokens) == len(labels) == 100
    assert Letters().decode(learned) == example.answer and learned[-1] == 0


def test_lstm_learns_and_accepts_missing_values(tmp_path):
    """The baseline beats guessing on simulated cases by far."""
    pytest.importorskip("torch")
    from ran_rca.training.lstm import LstmClassifier

    tests = _cases(40, seed=2)
    del tests[0].records[5:], tests[1].records[0]["ue_speed_kmh"]
    predictions = LstmClassifier().fit(_cases(160, seed=1), epochs=30).predict(tests)
    assert sum(p == case.label for p, case in zip(predictions, tests, strict=True)) > 24
    with pytest.raises(ValueError):
        LstmClassifier().fit([])


def test_scripts_run_one_after_the_other(tmp_path):
    """Simulated files can be used for training directly."""
    files = [str(tmp_path / "train.jsonl"), str(tmp_path / "test.jsonl")]
    for seed, path in enumerate(files):
        command = [sys.executable, "scripts/simulate_cases.py", path, "16", "--seed", str(seed)]
        subprocess.run(command, check=True)
    pytest.importorskip("torch")
    command = [sys.executable, "scripts/train_model.py", "lstm", *files, "--output", str(tmp_path / "out")]
    shown = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    saved = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert shown["accuracy"] == saved["accuracy"] and len(saved["predictions"]) == 16
