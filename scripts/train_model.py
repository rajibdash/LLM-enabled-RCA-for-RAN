# Author: Rajib Dash
"""Train and test one of the paper's methods on labeled cases.

    python scripts/train_model.py seka train.jsonl test.jsonl --output results/seka

Methods: seka, structured, explanation and vanilla are the paper's fine-tuning
variants. prompt asks the untrained model, and lstm is the baseline without a
language model. The case files have the format of ``rca-evaluate``, for example
from ``convert_telelogs.py`` or ``simulate_cases.py``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from ran_rca.evaluation import metrics
from ran_rca.evaluation.benchmark import LabeledCase, load_cases
from ran_rca.training.finetune import TrainingSettings, answer, train
from ran_rca.training.lstm import LstmClassifier
from ran_rca.training.variants import VARIANTS, build_examples, read_answer


def run_language_model(
    args: argparse.Namespace, training: list[LabeledCase], tests: list[LabeledCase]
) -> tuple[list[str], dict[str, Any]]:
    """Train unless only prompting, then return the predictions and details."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device, precision)
    settings = TrainingSettings(epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed)
    variant = "structured" if args.method == "prompt" else args.method
    if args.method != "prompt":
        started = time.monotonic()

        def report(epoch: int, loss: float) -> None:
            """Show the progress."""
            print(f"epoch {epoch}: loss {loss:.4f}, {time.monotonic() - started:.0f} s", flush=True)

        model = train(model, tokenizer, build_examples(training, variant), settings, report)
        if args.output:
            model.save_pretrained(args.output)
    examples = build_examples(tests, variant)
    replies = [answer(model, tokenizer, item.question, settings.max_tokens) for item in examples]
    read = [read_answer(reply) for reply in replies]
    details: dict[str, Any] = {"answers": replies}
    if args.method in ("explanation", "seka"):
        details["path_consistency"] = metrics.path_consistency(
            [item.checks for item in examples], [checks for _, checks in read]
        )
    return [cause for cause, _ in read], details


def main() -> None:
    """Train, test and print the result."""
    parser = argparse.ArgumentParser(description="Train and test one of the paper's methods.")
    parser.add_argument("method", choices=[*VARIANTS, "prompt", "lstm"])
    parser.add_argument("train", help="training cases, JSON Lines")
    parser.add_argument("test", help="test cases, JSON Lines")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="base model")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0, help="the paper averages ten runs")
    parser.add_argument("--output", help="folder for the trained matrices and results.json")
    args = parser.parse_args()

    training, tests = load_cases(args.train), load_cases(args.test)
    if args.method == "lstm":
        predictions, details = LstmClassifier().fit(training, seed=args.seed).predict(tests), {}
    else:
        predictions, details = run_language_model(args, training, tests)
    labels = [case.label for case in tests]
    result = {
        "method": args.method,
        "accuracy": metrics.accuracy(labels, predictions),
        "macro_f1": metrics.macro_f1(labels, predictions),
        "accuracy_by_cause": metrics.accuracy_by_cause(labels, predictions),
        "labels": labels,
        "predictions": predictions,
        **details,
    }
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        Path(args.output, "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    hidden = ("labels", "predictions", "answers")
    shown = {name: value for name, value in result.items() if name not in hidden}
    print(json.dumps(shown, indent=2))


if __name__ == "__main__":
    main()
