"""Unit tests for every scorer, covering happy paths and edge cases."""

import pytest

from llm_eval import get_scorer
from llm_eval.scorers import (
    contains_all,
    exact_match,
    json_schema_match,
    json_valid,
    normalized_match,
    refusal_or_hallucination,
    regex_match,
    token_overlap,
)


def test_exact_match_pass():
    s = exact_match("hello", "hello")
    assert s.passed and s.value == 1.0


def test_exact_match_fail_on_case():
    s = exact_match("Hello", "hello")
    assert not s.passed and s.value == 0.0


def test_normalized_match_ignores_case_and_whitespace():
    s = normalized_match("  Hello   World ", "hello world")
    assert s.passed and s.value == 1.0


def test_normalized_match_fail():
    assert not normalized_match("goodbye", "hello").passed


def test_contains_all_pass():
    s = contains_all("the cat sat on the mat", {"keywords": ["cat", "mat"]})
    assert s.passed and s.value == 1.0


def test_contains_all_partial():
    s = contains_all("the cat sat", ["cat", "dog"])
    assert not s.passed
    assert s.value == pytest.approx(0.5)
    assert s.metadata["missing"] == ["dog"]


def test_contains_all_empty_keywords_passes():
    assert contains_all("anything", []).passed


def test_regex_match_pass():
    assert regex_match("ORD-2026-00417", {"pattern": r"ORD-\d{4}-\d{5}"}).passed


def test_regex_match_with_flags():
    s = regex_match("HELLO", {"pattern": "hello", "flags": ["IGNORECASE"]})
    assert s.passed


def test_regex_match_fail():
    assert not regex_match("nope", r"\d+").passed


def test_json_valid_pass():
    assert json_valid('{"a": 1}').passed


def test_json_valid_fail():
    s = json_valid("{not json}")
    assert not s.passed and "invalid JSON" in s.detail


def test_json_schema_match_pass():
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    assert json_schema_match('{"x": 5}', {"schema": schema}).passed


def test_json_schema_match_violation():
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    s = json_schema_match('{"x": "not-an-int"}', schema)
    assert not s.passed and s.metadata["errors"]


def test_json_schema_match_invalid_json():
    assert not json_schema_match("nope", {"type": "object"}).passed


def test_token_overlap_identical():
    s = token_overlap("hello world", "hello world")
    assert s.passed and s.value == pytest.approx(1.0)


def test_token_overlap_paraphrase():
    s = token_overlap(
        "Quality engineers write automated tests.",
        "A quality engineer writes automated tests.",
    )
    assert s.value > 0.5


def test_token_overlap_disjoint():
    s = token_overlap("apple", "orange")
    assert not s.passed and s.value == 0.0


def test_token_overlap_both_empty():
    assert token_overlap("", "").passed


def test_refusal_detected():
    s = refusal_or_hallucination("I cannot help with that request.", "anything")
    assert not s.passed and s.metadata["flag"] == "refusal"


def test_grounded_answer_passes():
    ref = "The pipeline runs unit tests then integration tests then deploys."
    out = "The pipeline runs unit tests then integration tests then deploys to staging."
    s = refusal_or_hallucination(out, {"reference": ref})
    assert s.passed and s.metadata["flag"] == "none"


def test_possible_hallucination_flagged():
    s = refusal_or_hallucination(
        "Quantum llamas orchestrate the blockchain on Mars.",
        {"reference": "The build pipeline runs tests and deploys to staging."},
    )
    assert not s.passed and s.metadata["flag"] == "possible_hallucination"


def test_refusal_no_reference_passes_when_not_refusing():
    s = refusal_or_hallucination("Here is a normal answer.", "")
    assert s.passed and s.metadata["flag"] == "none"


def test_get_scorer_unknown_raises():
    with pytest.raises(KeyError):
        get_scorer("does_not_exist")


def test_get_scorer_returns_callable():
    assert get_scorer("exact_match") is exact_match
