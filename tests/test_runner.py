"""Tests for the runner: dataset loading, aggregation, and the CI gate."""

from pathlib import Path

import pytest

from llm_eval import MockModel, gate_failed, load_dataset, run_cases, run_dataset
from llm_eval.runner import Case, run_cases as _run_cases

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "qa_pairs.jsonl"


def test_bundled_dataset_loads():
    cases = load_dataset(DATASET)
    assert len(cases) == 12
    assert all(isinstance(c, Case) for c in cases)


def test_mock_model_passes_bundled_dataset():
    # The MockModel echoes each prompt; the dataset is designed so the echo
    # satisfies every scorer. The aggregate must be a perfect pass.
    result = run_dataset(MockModel(), DATASET)
    assert result.total == 12
    assert result.passed == 12
    assert result.pass_rate == pytest.approx(1.0)
    assert not gate_failed(result)


def test_canned_responses_route_by_prompt():
    model = MockModel(responses={"ping": "pong"}, echo=False)
    cases = [Case(id="c1", prompt="ping", expected="pong", scorer="exact_match")]
    result = run_cases(model, cases)
    assert result.results[0].output == "pong"
    assert result.passed == 1


def test_failing_case_lowers_pass_rate():
    model = MockModel()  # echoes
    cases = [
        Case(id="ok", prompt="same", expected="same", scorer="exact_match"),
        Case(id="bad", prompt="echoed", expected="different", scorer="exact_match"),
    ]
    result = run_cases(model, cases)
    assert result.passed == 1 and result.failed == 1
    assert result.pass_rate == pytest.approx(0.5)


def test_gate_threshold_semantics():
    model = MockModel()
    cases = [
        Case(id="a", prompt="x", expected="x", scorer="exact_match"),
        Case(id="b", prompt="y", expected="z", scorer="exact_match"),
    ]
    result = run_cases(model, cases)  # 50% pass rate
    assert gate_failed(result, threshold=0.8)  # below 80% -> fails
    assert not gate_failed(result, threshold=0.5)  # exactly at 50% -> passes


def test_case_threshold_is_respected():
    # token_overlap returns a partial score; a high per-case threshold fails it.
    model = MockModel(responses={"p": "hello there world"}, echo=False)
    case = Case(
        id="t", prompt="p", expected="hello", scorer="token_overlap", threshold=0.99
    )
    result = _run_cases(model, [case])
    assert not result.results[0].passed


def test_load_dataset_missing_field(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "prompt": "p", "scorer": "exact_match"}\n')
    with pytest.raises(ValueError, match="missing required field"):
        load_dataset(bad)


def test_load_dataset_invalid_json(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not valid}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(bad)


def test_load_dataset_skips_blank_lines(tmp_path):
    ds = tmp_path / "ds.jsonl"
    ds.write_text(
        '\n{"id": "a", "prompt": "p", "expected": "p", "scorer": "exact_match"}\n\n'
    )
    assert len(load_dataset(ds)) == 1
