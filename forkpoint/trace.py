"""Trace loading and normalization for forkpoint.

A *trace* is one execution of an agent on a task. forkpoint reduces each trace to
a canonical :class:`Trajectory` — the ordered sequence of tool calls the agent
made — so that many traces of the *same task* can be compared structurally.

Two input formats are supported:

1. **OpenTelemetry gen_ai** (the CNCF-standardized convention). A JSON object with
   a ``spans`` list, or a bare JSON list of spans. A span is treated as a tool call
   when ``gen_ai.operation.name == "execute_tool"`` or it carries a
   ``gen_ai.tool.name`` attribute. Arguments come from
   ``gen_ai.tool.call.arguments`` (a JSON string, per the spec). Spans are ordered
   by ``start_time_unix_nano`` when present, otherwise by file order.

2. **Native** — a compact format for hand-written fixtures / non-OTel exporters::

       {"task": "search-and-answer",
        "trajectory": [{"tool": "search", "arguments": {"q": "x"}, "status": "ok"}]}

All parsing failures raise :class:`TraceError` with the offending file path, so a
malformed trace never silently degrades the analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Step", "Trajectory", "TraceError", "load_trace", "load_traces", "iter_trace_paths"]


class TraceError(ValueError):
    """Raised when a trace file cannot be parsed into a trajectory."""


@dataclass(frozen=True)
class Step:
    """A single tool call within a trajectory."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"

    def signature(self, *, include_args: bool) -> str:
        """Stable key used to group steps in the behavior tree.

        With ``include_args`` the canonicalized arguments are folded in, so two
        calls to the same tool with different arguments count as a divergence.
        """
        if not include_args:
            return self.tool
        return f"{self.tool}({_canonical(self.arguments)})"


@dataclass(frozen=True)
class Trajectory:
    """One agent run reduced to its ordered tool calls."""

    steps: tuple[Step, ...]
    source: str = "<memory>"
    task: str | None = None

    def __len__(self) -> int:
        return len(self.steps)

    def tool_path(self) -> tuple[str, ...]:
        """The ordered tool names — the coarsest behavioral fingerprint."""
        return tuple(s.tool for s in self.steps)


def _canonical(value: Any) -> str:
    """Deterministic, order-insensitive string for dict keys / argument values."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _as_dict(value: Any) -> dict[str, Any]:
    """Coerce tool arguments into a dict; JSON strings are decoded per the OTel spec."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {"_raw": value}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {"_value": value}


# ---------------------------------------------------------------------------
# Native format
# ---------------------------------------------------------------------------

def _parse_native(doc: dict[str, Any], source: str) -> Trajectory:
    raw_steps = doc.get("trajectory")
    if not isinstance(raw_steps, list):
        raise TraceError(f"{source}: 'trajectory' must be a list, got {type(raw_steps).__name__}")
    steps: list[Step] = []
    for i, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            raise TraceError(f"{source}: trajectory[{i}] must be an object, got {type(raw).__name__}")
        tool = raw.get("tool") or raw.get("name")
        if not isinstance(tool, str) or not tool:
            raise TraceError(f"{source}: trajectory[{i}] is missing a non-empty 'tool' name")
        steps.append(
            Step(
                tool=tool,
                arguments=_as_dict(raw.get("arguments") or raw.get("args")),
                status=str(raw.get("status", "ok")),
            )
        )
    task = doc.get("task")
    return Trajectory(steps=tuple(steps), source=source, task=task if isinstance(task, str) else None)


# ---------------------------------------------------------------------------
# OpenTelemetry gen_ai format
# ---------------------------------------------------------------------------

_TOOL_NAME_KEYS = ("gen_ai.tool.name", "gen_ai.tool_name")
_ARG_KEYS = ("gen_ai.tool.call.arguments", "gen_ai.tool.arguments", "gen_ai.tool.input")
_STATUS_KEYS = ("gen_ai.tool.call.status", "gen_ai.tool.status")


def _attr_get(attrs: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in attrs:
            return attrs[key]
    return None


def _span_order_key(span: dict[str, Any], index: int) -> tuple[int, int]:
    for key in ("start_time_unix_nano", "startTimeUnixNano", "start_time"):
        val = span.get(key)
        if isinstance(val, (int, float)):
            return (0, int(val))
        if isinstance(val, str) and val.isdigit():
            return (0, int(val))
    # Fall back to declared order; the leading 1 keeps timed spans ahead of untimed.
    return (1, index)


def _is_tool_span(attrs: dict[str, Any]) -> bool:
    if attrs.get("gen_ai.operation.name") == "execute_tool":
        return True
    return any(k in attrs for k in _TOOL_NAME_KEYS)


def _span_status(span: dict[str, Any], attrs: dict[str, Any]) -> str:
    explicit = _attr_get(attrs, _STATUS_KEYS)
    if isinstance(explicit, str) and explicit:
        return explicit
    status = span.get("status")
    if isinstance(status, dict):
        code = status.get("code")
        if isinstance(code, str) and code:
            return "error" if code.upper() in {"ERROR", "STATUS_CODE_ERROR"} else "ok"
    return "ok"


def _parse_otel(spans: list[Any], source: str, task: str | None) -> Trajectory:
    ordered = sorted(
        (s for s in spans if isinstance(s, dict)),
        key=lambda pair: _span_order_key(pair, spans.index(pair)),
    )
    steps: list[Step] = []
    for span in ordered:
        attrs = span.get("attributes")
        if not isinstance(attrs, dict):
            attrs = {}
        if not _is_tool_span(attrs):
            continue
        tool = _attr_get(attrs, _TOOL_NAME_KEYS)
        if not isinstance(tool, str) or not tool:
            # A tool span with no resolvable name: fall back to the span name.
            tool = span.get("name") if isinstance(span.get("name"), str) else None
        if not tool:
            raise TraceError(f"{source}: found a tool span without a resolvable tool name")
        steps.append(
            Step(
                tool=tool,
                arguments=_as_dict(_attr_get(attrs, _ARG_KEYS)),
                status=_span_status(span, attrs),
            )
        )
    return Trajectory(steps=tuple(steps), source=source, task=task)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def load_trace(path: str | Path) -> Trajectory:
    """Load and normalize a single trace file into a :class:`Trajectory`."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - filesystem-dependent
        raise TraceError(f"{p}: cannot read file ({exc})") from exc
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TraceError(f"{p}: invalid JSON ({exc})") from exc

    source = str(p)
    if isinstance(doc, dict) and "trajectory" in doc:
        return _parse_native(doc, source)
    if isinstance(doc, dict) and "spans" in doc:
        spans = doc.get("spans")
        if not isinstance(spans, list):
            raise TraceError(f"{source}: 'spans' must be a list")
        task = doc.get("task") if isinstance(doc.get("task"), str) else None
        return _parse_otel(spans, source, task)
    if isinstance(doc, list):
        return _parse_otel(doc, source, None)
    raise TraceError(
        f"{source}: unrecognized trace format — expected a native trace with 'trajectory', "
        "an OTel document with 'spans', or a bare list of spans"
    )


def iter_trace_paths(paths: list[str | Path]) -> list[Path]:
    """Expand file/dir arguments into a sorted list of ``.json`` trace files."""
    resolved: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            resolved.extend(sorted(p.glob("*.json")))
        else:
            resolved.append(p)
    if not resolved:
        raise TraceError("no trace files found in the given paths")
    return resolved


def load_traces(paths: list[str | Path]) -> list[Trajectory]:
    """Load every trace referenced by ``paths`` (files or directories)."""
    return [load_trace(p) for p in iter_trace_paths(paths)]
