# Author: Rajib Dash
"""The paper's baseline without a language model: a small LSTM.

It reads the measurements as a series of numbers. The paper does not describe
its size or training, so those are this project's choice. Needs
``pip install ".[train]"``.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ran_rca.common.numbers import to_number
from ran_rca.evaluation.benchmark import LabeledCase

_HIDDEN = 64


def _numbers(record: dict[str, Any]) -> dict[str, float]:
    """Return every number in a record. Lists become one entry per position."""
    found = {}
    for name, value in record.items():
        items = value if isinstance(value, list) else [value]
        for position, item in enumerate(items):
            try:
                found[f"{name}/{position}"] = to_number(item)
            except (TypeError, ValueError, OverflowError):
                continue
    found.pop("timestamp/0", None)
    return found


class _Network(torch.nn.Module):
    """An LSTM followed by one linear layer."""

    def __init__(self, inputs: int, outputs: int) -> None:
        """Create a network for this many values and causes."""
        super().__init__()
        self.lstm = torch.nn.LSTM(inputs, _HIDDEN, batch_first=True)
        self.output = torch.nn.Linear(_HIDDEN, outputs)

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        """Return one score per cause for each series."""
        states, _ = self.lstm(series)
        return self.output(states.mean(dim=1))


class LstmClassifier:
    """Learns causes from series of measurements."""

    def fit(self, cases: Sequence[LabeledCase], epochs: int = 60, seed: int = 0) -> LstmClassifier:
        """Train on labeled cases and return itself."""
        if not cases:
            raise ValueError("no training cases")
        torch.manual_seed(seed)
        self._labels = sorted({case.label for case in cases})
        rows = [_numbers(record) for case in cases for record in case.records]
        self._names = sorted({name for row in rows for name in row})
        self._length = max(len(case.records) for case in cases)
        values = torch.tensor([[row.get(name, float("nan")) for name in self._names] for row in rows])
        known = ~values.isnan()
        count = known.sum(dim=0).clamp(min=1)
        self._mean = values.nan_to_num().sum(dim=0) / count
        spread = ((values - self._mean).nan_to_num() ** 2).sum(dim=0) / count
        self._scale = spread.sqrt().clamp(min=1e-6)

        inputs = self._tensor(cases)
        targets = torch.tensor([self._labels.index(case.label) for case in cases])
        self._network = _Network(len(self._names), len(self._labels))
        optimizer = torch.optim.AdamW(self._network.parameters(), lr=3e-3)
        for _ in range(epochs):
            for batch in torch.randperm(len(cases)).split(16):
                loss = torch.nn.functional.cross_entropy(self._network(inputs[batch]), targets[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return self

    def predict(self, cases: Sequence[LabeledCase]) -> list[str]:
        """Return the most likely cause of each case."""
        with torch.no_grad():
            scores = self._network(self._tensor(cases))
        return [self._labels[int(index)] for index in scores.argmax(dim=1)]

    def _tensor(self, cases: Sequence[LabeledCase]) -> torch.Tensor:
        """Return the normalized values as cases x time x values. Missing
        values and missing times become the average, which is 0."""
        result = torch.zeros(len(cases), self._length, len(self._names))
        for i, case in enumerate(cases):
            for j, record in enumerate(case.records[: self._length]):
                row = _numbers(record)
                values = torch.tensor([row.get(name, float("nan")) for name in self._names])
                result[i, j] = ((values - self._mean) / self._scale).nan_to_num()
        return result
