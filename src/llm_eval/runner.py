"""JSONL-driven evaluation runner.

Loads a dataset of cases, runs each prompt through a :class:`~llm_eval.models.Model`,
applies the named scorer, and aggregates into a structured result that the CLI
turns into a table plus a CI pass/fail gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .models import Model
from .scorers import Score, get_scorer

#: Default pass threshold for a case when the dataset doesn't specify one.
DEFAULT_CASE_THRESHOLD = 1.0

#: Default overall pass-rate gate.
DEFAULT_GATE = 1.0


@dataclass
class Case:
    """A single evaluation case loaded from the dataset."""

    id: str
    prompt: str
    expected: Any
    scorer: str
    threshold: float = DEFAULT_CASE_THRESHOLD


@dataclass
class CaseResult:
    """The outcome of evaluating one case."""

    case: Case
    output: str
    score: Score

    @property
    def passed(self) -> bool:
        # A case passes if the scorer says so AND clears its score threshold.
        return self.score.passed and self.score.value >= self.case.threshold


@dataclass
class RunResult:
    """Aggregate result across all cases."""

    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 1.0


def load_dataset(path: str | Path) -> list[Case]:
    """Parse a JSONL dataset into :class:`Case` objects.

    Each non-empty line must be a JSON object with ``id``, ``prompt``,
    ``expected``, and ``scorer``; ``threshold`` is optional.
    """
    cases: list[Case] = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw or raw.startswith("//"):
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            for required in ("id", "prompt", "expected", "scorer"):
                if required not in record:
                    raise ValueError(
                        f"{path}:{lineno}: case is missing required field {required!r}"
                    )
            cases.append(
                Case(
                    id=str(record["id"]),
                    prompt=record["prompt"],
                    expected=record["expected"],
                    scorer=record["scorer"],
                    threshold=float(record.get("threshold", DEFAULT_CASE_THRESHOLD)),
                )
            )
    return cases


def run_cases(model: Model, cases: Iterable[Case]) -> RunResult:
    """Run a model over ``cases`` and return the aggregate result."""
    result = RunResult()
    for case in cases:
        scorer = get_scorer(case.scorer)
        output = model.generate(case.prompt)
        score = scorer(output, case.expected)
        result.results.append(CaseResult(case=case, output=output, score=score))
    return result


def run_dataset(model: Model, path: str | Path) -> RunResult:
    """Convenience: load a dataset and run it in one call."""
    return run_cases(model, load_dataset(path))


def gate_failed(result: RunResult, threshold: float = DEFAULT_GATE) -> bool:
    """Return True when the run's pass rate is below ``threshold``.

    The CLI uses this to decide its exit code, making the harness a usable CI
    gate: a True result is "worthy of a non-zero exit".
    """
    return result.pass_rate < threshold
