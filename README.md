# llm-eval-harness

> A small, offline-first harness for regression-testing LLM output in CI.

[![CI](https://github.com/agiletester365-spec/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/agiletester365-spec/llm-eval-harness/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Built by **Vishal Patel**, a Senior SDET focused on AI / Agentic QA.

## Why

LLM outputs are non-deterministic. A prompt that returns a perfectly good answer
today can drift tomorrow after a model upgrade, a prompt tweak, or a temperature
change — and a unit test asserting `==` on a single golden string is far too
brittle to catch real regressions without drowning you in false alarms.

This harness gives you the missing middle ground: a set of pluggable **scorers**
(exact, normalized, keyword, regex, JSON-schema, token-overlap, and a
refusal/hallucination heuristic) driven by a **JSONL dataset**, with an aggregate
**pass-rate gate** that exits non-zero in CI. You wire it into a pipeline the
same way you'd wire `pytest`, and it fails the build when answer quality drops
below a threshold you control.

The whole suite runs **offline** — a deterministic `MockModel` means no API keys
and no network in CI. Plug in a real model (Anthropic adapter included) only when
you want to evaluate live responses.

## Features

- **Pluggable `Model` interface** — `MockModel` (deterministic, offline) plus an
  optional `AnthropicModel` adapter using the official SDK.
- **Eight scorers** — lexical, structural, and heuristic, each returning a score
  in `[0, 1]` plus a `passed` flag and a human-readable detail string.
- **JSONL-driven runner** — describe cases as data; per-case and overall
  thresholds.
- **CI gate** — a single CLI command that prints a table and exits non-zero when
  the pass rate falls below your threshold.
- **No heavy deps** — runtime needs only `jsonschema`; the CLI is pure stdlib.

## Install

```bash
git clone https://github.com/agiletester365-spec/llm-eval-harness.git
cd llm-eval-harness
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # runtime + pytest
# optional, for real model runs:
pip install -e ".[anthropic]"
```

Requires Python 3.11+.

## Quickstart

Run the bundled dataset against the offline `MockModel`:

```bash
python -m llm_eval --dataset datasets/qa_pairs.jsonl --model mock
```

Sample output:

```text
STATUS  ID                SCORER                    SCORE  DETAIL
------  ----------------  ------------------------  -----  --------------------
PASS    capital-france    exact_match               1.00   exact match
PASS    greeting-case     normalized_match          1.00   normalized match
PASS    python-keywords   contains_all              1.00   all keywords present
PASS    order-id-format   regex_match               1.00   regex matched
PASS    json-output       json_valid                1.00   valid JSON
PASS    json-schema-user  json_schema_match         1.00   valid against schema
PASS    semantic-overlap  token_overlap             0.74   token F1=0.74
PASS    grounded-answer   refusal_or_hallucination  1.00   grounding=1.00
PASS    weather-keywords  contains_all              1.00   all keywords present
PASS    iso-date          regex_match               1.00   regex matched
PASS    json-array        json_valid                1.00   valid JSON
PASS    summary-overlap   token_overlap             0.64   token F1=0.64

Summary: 12/12 passed (pass rate 100%, gate 100%)
GATE PASSED.
```

The process exits `0` on a passing gate and `1` when the pass rate is below
`--threshold` (default `1.0`), so it drops straight into a CI step:

```bash
python -m llm_eval --dataset datasets/qa_pairs.jsonl --model mock --threshold 0.9
```

After `pip install -e .`, the console script `llm-eval` is equivalent to
`python -m llm_eval`.

## Scorers

Each scorer is a function `(output, expected) -> Score`. The semantic and
refusal/hallucination scorers are **heuristics**, not ground truth — see the
caveats column.

| Scorer | `expected` shape | What it measures |
| --- | --- | --- |
| `exact_match` | string | Byte-for-byte equality. |
| `normalized_match` | string | Equality ignoring case and whitespace. |
| `contains_all` | `["kw", ...]` or `{"keywords": [...]}` | Fraction of keywords present; passes only when all are. |
| `regex_match` | pattern string or `{"pattern", "flags"}` | Whether the pattern matches the output. |
| `json_valid` | (ignored) | Whether the output parses as JSON. |
| `json_schema_match` | schema dict or `{"schema": ...}` | JSON parses **and** validates against a JSON Schema (`jsonschema`). |
| `token_overlap` | string | Token-set F1 as a *cheap lexical proxy* for similarity — **not** semantic meaning. Paraphrases with no shared words score 0. |
| `refusal_or_hallucination` | string or `{"reference": ...}` | Flags canned refusals, and flags low word-overlap with a reference as *possible* unsupported content. A coarse smoke alarm — it cannot catch a fluent, on-topic falsehood, and false-positives on legitimate answers that use different vocabulary. |

Every case in the dataset is a JSON object:

```json
{"id": "capital-france", "prompt": "...", "expected": "...", "scorer": "exact_match", "threshold": 1.0}
```

`threshold` is optional (defaults to `1.0`) and gates a single case's score in
addition to the scorer's own `passed` flag.

## How to plug in a real model (optional)

The harness never needs a real model for its tests, but you can evaluate live
responses by swapping in the Anthropic adapter. It uses the official SDK and is
guarded so it only activates when an API key is present:

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=sk-ant-...
python -m llm_eval --dataset datasets/qa_pairs.jsonl --model anthropic
```

Programmatically:

```python
from llm_eval import AnthropicModel, run_dataset, gate_failed

model = AnthropicModel(model="claude-opus-4-8")  # reads ANTHROPIC_API_KEY
result = run_dataset(model, "datasets/qa_pairs.jsonl")
print(f"{result.passed}/{result.total} passed")
raise SystemExit(1 if gate_failed(result, threshold=0.9) else 0)
```

Implement your own adapter by subclassing `Model` and defining
`generate(self, prompt: str) -> str` — any backend (OpenAI, a local model, an
HTTP service) drops in the same way.

## Project layout

```
llm-eval-harness/
├── src/llm_eval/
│   ├── __init__.py        # public API
│   ├── __main__.py        # python -m llm_eval
│   ├── cli.py             # argparse CLI + table rendering + gate
│   ├── models.py          # Model ABC, MockModel, AnthropicModel
│   ├── runner.py          # dataset loading, aggregation, gate
│   └── scorers.py         # the eight scorers + registry
├── datasets/
│   └── qa_pairs.jsonl     # bundled example cases
├── tests/                 # offline pytest suite (no keys, no network)
├── .github/workflows/ci.yml
├── pyproject.toml
└── LICENSE
```

## Testing

The entire suite runs offline with no API keys and no network:

```bash
pytest -q
```

CI runs the same command on Python 3.11 and 3.12 via GitHub Actions.

## License

MIT © 2026 Vishal Patel — see [LICENSE](LICENSE).
