"""Command-line interface for the evaluation harness.

Usage::

    python -m llm_eval --dataset datasets/qa_pairs.jsonl --model mock

Prints a per-case table and a summary, and exits non-zero when the overall pass
rate falls below ``--threshold`` so it can gate a CI pipeline.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .models import MockModel, Model
from .runner import DEFAULT_GATE, RunResult, gate_failed, run_dataset


def build_model(name: str) -> Model:
    """Construct a model by CLI name. Only 'mock' runs offline."""
    if name == "mock":
        return MockModel()
    if name == "anthropic":
        from .models import AnthropicModel

        return AnthropicModel()
    raise SystemExit(f"Unknown model {name!r}. Choose from: mock, anthropic")


def _truncate(text: str, width: int) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def format_table(result: RunResult) -> str:
    """Render the per-case results as a fixed-width text table."""
    headers = ("STATUS", "ID", "SCORER", "SCORE", "DETAIL")
    rows = [
        (
            "PASS" if r.passed else "FAIL",
            _truncate(r.case.id, 20),
            _truncate(r.case.scorer, 24),
            f"{r.score.value:.2f}",
            _truncate(r.score.detail, 40),
        )
        for r in result.results
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]

    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    lines = [fmt(headers), fmt(["-" * w for w in widths])]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-eval",
        description="Evaluate LLM responses against a JSONL dataset and gate on the pass rate.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a JSONL dataset of evaluation cases.",
    )
    parser.add_argument(
        "--model",
        default="mock",
        help="Model to evaluate: 'mock' (offline, default) or 'anthropic'.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_GATE,
        help="Minimum overall pass rate to succeed (0.0-1.0). Default: %(default)s.",
    )
    args = parser.parse_args(argv)

    model = build_model(args.model)
    result = run_dataset(model, args.dataset)

    print(format_table(result))
    print()
    print(
        f"Summary: {result.passed}/{result.total} passed "
        f"(pass rate {result.pass_rate:.0%}, gate {args.threshold:.0%})"
    )

    if gate_failed(result, args.threshold):
        print("GATE FAILED: pass rate below threshold.")
        return 1
    print("GATE PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
