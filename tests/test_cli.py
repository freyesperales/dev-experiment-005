"""Tests for the CLI, including the CI fail-under gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forkpoint.cli import main


def write_run(dir_: Path, name: str, tools: list[str]) -> None:
    doc = {"task": "t", "trajectory": [{"tool": t, "arguments": {}} for t in tools]}
    (dir_ / name).write_text(json.dumps(doc), encoding="utf-8")


def test_analyze_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "a.json", ["x", "y"])
    write_run(tmp_path, "b.json", ["x", "z"])
    code = main(["analyze", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "PRIMARY FORK at step 2" in out
    assert "behavior tree:" in out


def test_analyze_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "a.json", ["x", "y"])
    write_run(tmp_path, "b.json", ["x", "z"])
    code = main(["analyze", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out)
    assert payload["num_runs"] == 2
    assert payload["primary_fork"]["step"] == 2


def test_fail_under_gate_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "a.json", ["x", "y"])
    write_run(tmp_path, "b.json", ["x", "z"])
    code = main(["analyze", str(tmp_path), "--fail-under", "0.99"])
    err = capsys.readouterr().err
    assert code == 1
    assert "FAIL" in err


def test_fail_under_gate_passes(tmp_path: Path) -> None:
    write_run(tmp_path, "a.json", ["x", "y"])
    write_run(tmp_path, "b.json", ["x", "y"])  # identical -> stable
    code = main(["analyze", str(tmp_path), "--fail-under", "0.9"])
    assert code == 0


def test_fail_under_out_of_range(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "a.json", ["x"])
    code = main(["analyze", str(tmp_path), "--fail-under", "1.5"])
    assert code == 2
    assert "between 0.0 and 1.0" in capsys.readouterr().err


def test_bad_trace_reports_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "bad.json").write_text("{ broken", encoding="utf-8")
    code = main(["analyze", str(tmp_path / "bad.json")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_single_trace_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_run(tmp_path, "a.json", ["x", "y"])
    code = main(["analyze", str(tmp_path / "a.json")])
    assert code == 0
    assert "only one trace" in capsys.readouterr().err


def test_strict_args_changes_result(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Same tool path, differing args: lenient sees no fork, strict does.
    (tmp_path / "a.json").write_text(
        json.dumps({"trajectory": [{"tool": "s", "arguments": {"q": "x"}}]}), encoding="utf-8")
    (tmp_path / "b.json").write_text(
        json.dumps({"trajectory": [{"tool": "s", "arguments": {"q": "y"}}]}), encoding="utf-8")

    main(["analyze", str(tmp_path), "--json"])
    lenient = json.loads(capsys.readouterr().out)
    assert lenient["primary_fork"] is None

    main(["analyze", str(tmp_path), "--strict-args", "--json"])
    strict = json.loads(capsys.readouterr().out)
    assert strict["primary_fork"] is not None
    assert strict["primary_fork"]["step"] == 1


def test_examples_corpus_forks_at_step_two(capsys: pytest.CaptureFixture[str]) -> None:
    examples = Path(__file__).resolve().parent.parent / "examples"
    if not any(examples.glob("run*.json")):
        pytest.skip("example corpus not generated")
    code = main(["analyze", str(examples), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["num_runs"] == 6
    assert payload["primary_fork"]["step"] == 2
