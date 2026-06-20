"""llm-eval-harness: a small, offline-first harness for regression-testing LLM output."""

from .models import AnthropicModel, MockModel, Model
from .runner import (
    Case,
    CaseResult,
    RunResult,
    gate_failed,
    load_dataset,
    run_cases,
    run_dataset,
)
from .scorers import SCORERS, Score, get_scorer

__version__ = "0.1.0"

__all__ = [
    "Model",
    "MockModel",
    "AnthropicModel",
    "Case",
    "CaseResult",
    "RunResult",
    "load_dataset",
    "run_cases",
    "run_dataset",
    "gate_failed",
    "Score",
    "SCORERS",
    "get_scorer",
    "__version__",
]
