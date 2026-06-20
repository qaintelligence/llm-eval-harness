"""CLI smoke tests: exit-code behaviour for passing and failing gates."""

import subprocess
import sys
from pathlib import Path

import pytest

from llm_eval.cli import main

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "qa_pairs.jsonl"


def test_cli_pass_via_import(capsys):
    code = main(["--dataset", str(DATASET), "--model", "mock", "--threshold", "1.0"])
    out = capsys.readouterr().out
    assert code == 0
    assert "GATE PASSED" in out
    assert "12/12 passed" in out


def test_cli_fail_when_threshold_unreachable(tmp_path, capsys):
    # A dataset the echo MockModel cannot satisfy -> pass rate 0 -> gate fails.
    ds = tmp_path / "fail.jsonl"
    ds.write_text(
        '{"id": "x", "prompt": "echoed", "expected": "totally different", "scorer": "exact_match"}\n'
    )
    code = main(["--dataset", str(ds), "--model", "mock", "--threshold", "1.0"])
    out = capsys.readouterr().out
    assert code == 1
    assert "GATE FAILED" in out


def test_cli_subprocess_exit_zero():
    result = subprocess.run(
        [sys.executable, "-m", "llm_eval", "--dataset", str(DATASET), "--model", "mock"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "GATE PASSED" in result.stdout


def test_cli_subprocess_exit_nonzero(tmp_path):
    ds = tmp_path / "fail.jsonl"
    ds.write_text(
        '{"id": "x", "prompt": "echoed", "expected": "different", "scorer": "exact_match"}\n'
    )
    result = subprocess.run(
        [sys.executable, "-m", "llm_eval", "--dataset", str(ds), "--model", "mock"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 1
    assert "GATE FAILED" in result.stdout


def test_cli_unknown_model_errors(tmp_path):
    ds = tmp_path / "ds.jsonl"
    ds.write_text(
        '{"id": "x", "prompt": "p", "expected": "p", "scorer": "exact_match"}\n'
    )
    with pytest.raises(SystemExit):
        main(["--dataset", str(ds), "--model", "nope"])
