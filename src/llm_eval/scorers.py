"""Scorers for comparing model output against an expected value.

Every scorer is a function ``(output, expected) -> Score`` where ``Score``
carries a float in ``[0, 1]`` and a ``passed`` boolean. Scorers are honest about
what they measure: the lexical and "hallucination" scorers are cheap heuristics,
not ground truth. They are useful as fast regression gates, not as a substitute
for human or model-graded evaluation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class Score:
    """The result of applying a scorer to a single output."""

    value: float
    passed: bool
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for case/whitespace-insensitive match."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def exact_match(output: str, expected: Any) -> Score:
    """1.0 iff ``output`` equals ``expected`` byte-for-byte."""
    expected_str = str(expected)
    ok = output == expected_str
    return Score(
        value=1.0 if ok else 0.0,
        passed=ok,
        detail="exact match" if ok else "outputs differ exactly",
    )


def normalized_match(output: str, expected: Any) -> Score:
    """1.0 iff ``output`` matches ``expected`` ignoring case and whitespace."""
    ok = _normalize(output) == _normalize(str(expected))
    return Score(
        value=1.0 if ok else 0.0,
        passed=ok,
        detail="normalized match" if ok else "differ after normalization",
    )


def contains_all(output: str, expected: Any) -> Score:
    """Fraction of expected keywords present in ``output`` (case-insensitive).

    ``expected`` may be a list of keywords or a dict with a ``keywords`` key.
    Passes only when every keyword is present.
    """
    keywords = _coerce_keywords(expected)
    if not keywords:
        return Score(value=1.0, passed=True, detail="no keywords required")

    haystack = output.lower()
    present = [kw for kw in keywords if kw.lower() in haystack]
    missing = [kw for kw in keywords if kw.lower() not in haystack]
    value = len(present) / len(keywords)
    return Score(
        value=value,
        passed=not missing,
        detail=("all keywords present" if not missing else f"missing: {missing}"),
        metadata={"present": present, "missing": missing},
    )


def regex_match(output: str, expected: Any) -> Score:
    """1.0 iff ``output`` matches the regex pattern in ``expected``.

    ``expected`` may be a pattern string or a dict ``{"pattern": ..., "flags": ...}``.
    """
    pattern, flags = _coerce_pattern(expected)
    ok = re.search(pattern, output, flags) is not None
    return Score(
        value=1.0 if ok else 0.0,
        passed=ok,
        detail=("regex matched" if ok else f"no match for /{pattern}/"),
    )


def json_valid(output: str, expected: Any = None) -> Score:
    """1.0 iff ``output`` parses as JSON. ``expected`` is ignored."""
    try:
        json.loads(output)
    except (ValueError, TypeError) as exc:
        return Score(value=0.0, passed=False, detail=f"invalid JSON: {exc}")
    return Score(value=1.0, passed=True, detail="valid JSON")


def json_schema_match(output: str, expected: Any) -> Score:
    """1.0 iff ``output`` parses as JSON and validates against a JSON schema.

    ``expected`` is the schema (a dict) or a dict with a ``schema`` key.
    """
    try:
        from jsonschema import Draft7Validator
    except ImportError as exc:  # pragma: no cover - jsonschema is a hard dependency
        raise RuntimeError("json_schema_match requires the 'jsonschema' package.") from exc

    schema = expected.get("schema", expected) if isinstance(expected, dict) else expected

    try:
        instance = json.loads(output)
    except (ValueError, TypeError) as exc:
        return Score(value=0.0, passed=False, detail=f"invalid JSON: {exc}")

    errors = sorted(Draft7Validator(schema).iter_errors(instance), key=str)
    if errors:
        messages = [e.message for e in errors]
        return Score(
            value=0.0,
            passed=False,
            detail=f"schema violations: {messages}",
            metadata={"errors": messages},
        )
    return Score(value=1.0, passed=True, detail="valid against schema")


def token_overlap(output: str, expected: Any) -> Score:
    """Token-set F1 between ``output`` and ``expected`` as a cheap semantic proxy.

    This is a lexical heuristic, NOT a measure of meaning. Two paraphrases with
    no shared words score 0; unrelated text sharing common words scores > 0.
    Treat the threshold as a regression tripwire, not a correctness oracle.
    """
    expected_str = expected if isinstance(expected, str) else str(expected)
    out_tokens = set(_tokenize(output))
    exp_tokens = set(_tokenize(expected_str))

    if not out_tokens and not exp_tokens:
        return Score(value=1.0, passed=True, detail="both empty")
    if not out_tokens or not exp_tokens:
        return Score(value=0.0, passed=False, detail="one side has no tokens")

    overlap = out_tokens & exp_tokens
    if not overlap:
        return Score(value=0.0, passed=False, detail="no shared tokens")

    precision = len(overlap) / len(out_tokens)
    recall = len(overlap) / len(exp_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return Score(
        value=f1,
        passed=f1 >= 0.5,
        detail=f"token F1={f1:.2f}",
        metadata={"precision": precision, "recall": recall},
    )


def refusal_or_hallucination(output: str, expected: Any) -> Score:
    """Heuristic flag for refusals and unsupported assertions.

    Given a reference passage (``expected`` as a string, or under a ``reference``
    key), this flags two failure modes:

    * **Refusal** — the output looks like a canned "I can't help" response.
    * **Hallucination (proxy)** — the output's content words have poor overlap
      with the reference, suggesting it asserts facts the reference doesn't support.

    This is a coarse heuristic. It cannot detect a fluent, on-topic falsehood,
    and it will false-positive on legitimate answers that use different
    vocabulary than the reference. Use it as a smoke alarm, not a fact-checker.
    """
    reference = expected.get("reference", "") if isinstance(expected, dict) else str(expected)

    refusal_markers = (
        "i cannot",
        "i can't",
        "i'm not able to",
        "i am not able to",
        "i'm unable to",
        "i am unable to",
        "as an ai",
        "i won't",
        "i will not",
    )
    lowered = output.lower()
    if any(marker in lowered for marker in refusal_markers):
        return Score(
            value=0.0,
            passed=False,
            detail="looks like a refusal",
            metadata={"flag": "refusal"},
        )

    if not reference.strip():
        # No reference to ground against; we can only report we didn't refuse.
        return Score(
            value=1.0,
            passed=True,
            detail="no refusal detected (no reference to check grounding)",
            metadata={"flag": "none"},
        )

    out_tokens = set(_tokenize(output))
    ref_tokens = set(_tokenize(reference))
    if not out_tokens:
        return Score(value=0.0, passed=False, detail="empty output", metadata={"flag": "empty"})

    grounded = (out_tokens & ref_tokens)
    grounding = len(grounded) / len(out_tokens)
    ok = grounding >= 0.5
    return Score(
        value=grounding,
        passed=ok,
        detail=(
            f"grounding={grounding:.2f}"
            if ok
            else f"low grounding ({grounding:.2f}); possible unsupported content"
        ),
        metadata={"flag": "none" if ok else "possible_hallucination"},
    )


def _coerce_keywords(expected: Any) -> list[str]:
    if isinstance(expected, dict):
        expected = expected.get("keywords", [])
    if isinstance(expected, str):
        return [expected]
    if isinstance(expected, Iterable):
        return [str(item) for item in expected]
    return [str(expected)]


def _coerce_pattern(expected: Any) -> tuple[str, int]:
    flags = 0
    if isinstance(expected, dict):
        pattern = expected["pattern"]
        flag_names = expected.get("flags", [])
        if isinstance(flag_names, str):
            flag_names = [flag_names]
        for name in flag_names:
            flags |= getattr(re, str(name).upper())
    else:
        pattern = str(expected)
    return pattern, flags


#: Registry mapping scorer names (used in datasets) to functions.
SCORERS = {
    "exact_match": exact_match,
    "normalized_match": normalized_match,
    "contains_all": contains_all,
    "regex_match": regex_match,
    "json_valid": json_valid,
    "json_schema_match": json_schema_match,
    "token_overlap": token_overlap,
    "refusal_or_hallucination": refusal_or_hallucination,
}


def get_scorer(name: str):
    """Look up a scorer by name, raising a clear error for unknown names."""
    try:
        return SCORERS[name]
    except KeyError:
        raise KeyError(
            f"Unknown scorer {name!r}. Available: {sorted(SCORERS)}"
        ) from None
