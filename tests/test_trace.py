"""Tests for trace loading and normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forkpoint.trace import (
    Step,
    TraceError,
    Trajectory,
    iter_trace_paths,
    load_trace,
    load_traces,
)


def write(tmp_path: Path, name: str, doc: object) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_native_format(tmp_path: Path) -> None:
    doc = {
        "task": "t",
        "trajectory": [
            {"tool": "search", "arguments": {"q": "x"}, "status": "ok"},
            {"tool": "finish", "args": {"a": 1}},
        ],
    }
    traj = load_trace(write(tmp_path, "n.json", doc))
    assert traj.task == "t"
    assert traj.tool_path() == ("search", "finish")
    assert traj.steps[0] == Step("search", {"q": "x"}, "ok")
    assert traj.steps[1].status == "ok"  # default when omitted


def test_native_missing_tool_name(tmp_path: Path) -> None:
    doc = {"trajectory": [{"arguments": {}}]}
    with pytest.raises(TraceError, match="missing a non-empty 'tool'"):
        load_trace(write(tmp_path, "bad.json", doc))


def test_native_trajectory_not_list(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="'trajectory' must be a list"):
        load_trace(write(tmp_path, "bad.json", {"trajectory": "nope"}))


def test_otel_format_filters_and_orders(tmp_path: Path) -> None:
    # Two tool spans (out of order) plus one non-tool chat span that must be dropped.
    doc = {
        "spans": [
            {"name": "execute_tool b", "start_time_unix_nano": 200, "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "b",
                "gen_ai.tool.call.arguments": json.dumps({"k": 2}),
            }},
            {"name": "chat", "start_time_unix_nano": 50, "attributes": {
                "gen_ai.operation.name": "chat",
            }},
            {"name": "execute_tool a", "start_time_unix_nano": 100, "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "a",
                "gen_ai.tool.call.arguments": json.dumps({"k": 1}),
            }},
        ]
    }
    traj = load_trace(write(tmp_path, "o.json", doc))
    assert traj.tool_path() == ("a", "b")  # sorted by start time, chat dropped
    assert traj.steps[0].arguments == {"k": 1}


def test_otel_bare_list(tmp_path: Path) -> None:
    doc = [
        {"attributes": {"gen_ai.tool.name": "only", "gen_ai.tool.call.arguments": "{}"}},
    ]
    traj = load_trace(write(tmp_path, "list.json", doc))
    assert traj.tool_path() == ("only",)


def test_otel_status_from_span_status(tmp_path: Path) -> None:
    doc = {"spans": [
        {"attributes": {"gen_ai.tool.name": "x"}, "status": {"code": "ERROR"}},
    ]}
    traj = load_trace(write(tmp_path, "s.json", doc))
    assert traj.steps[0].status == "error"


def test_arguments_json_string_decoded(tmp_path: Path) -> None:
    doc = {"spans": [
        {"attributes": {"gen_ai.tool.name": "x", "gen_ai.tool.call.arguments": '{"a": [1, 2]}'}},
    ]}
    traj = load_trace(write(tmp_path, "a.json", doc))
    assert traj.steps[0].arguments == {"a": [1, 2]}


def test_arguments_invalid_json_string_preserved(tmp_path: Path) -> None:
    doc = {"spans": [
        {"attributes": {"gen_ai.tool.name": "x", "gen_ai.tool.call.arguments": "not json"}},
    ]}
    traj = load_trace(write(tmp_path, "a.json", doc))
    assert traj.steps[0].arguments == {"_raw": "not json"}


def test_invalid_json_file(tmp_path: Path) -> None:
    p = tmp_path / "broken.json"
    p.write_text("{ not json", encoding="utf-8")
    with pytest.raises(TraceError, match="invalid JSON"):
        load_trace(p)


def test_unrecognized_format(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="unrecognized trace format"):
        load_trace(write(tmp_path, "u.json", {"hello": "world"}))


def test_iter_trace_paths_expands_directory(tmp_path: Path) -> None:
    write(tmp_path, "a.json", {"trajectory": []})
    write(tmp_path, "b.json", {"trajectory": []})
    (tmp_path / "note.txt").write_text("ignore", encoding="utf-8")
    paths = iter_trace_paths([tmp_path])
    assert [p.name for p in paths] == ["a.json", "b.json"]


def test_iter_trace_paths_empty_raises() -> None:
    with pytest.raises(TraceError, match="no trace files"):
        iter_trace_paths([])


def test_load_traces_multiple(tmp_path: Path) -> None:
    write(tmp_path, "a.json", {"trajectory": [{"tool": "x"}]})
    write(tmp_path, "b.json", {"trajectory": [{"tool": "y"}]})
    trajs = load_traces([tmp_path])
    assert isinstance(trajs[0], Trajectory)
    assert {t.tool_path()[0] for t in trajs} == {"x", "y"}


def test_signature_include_args() -> None:
    s = Step("search", {"b": 2, "a": 1})
    assert s.signature(include_args=False) == "search"
    # canonicalization sorts keys deterministically
    assert s.signature(include_args=True) == 'search({"a": 1, "b": 2})'
