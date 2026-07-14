"""Command-line interface for forkpoint.

Usage::

    python -m forkpoint analyze RUN1.json RUN2.json ...   # files
    python -m forkpoint analyze traces/                    # a directory of *.json
    python -m forkpoint analyze traces/ --json             # machine-readable
    python -m forkpoint analyze traces/ --strict-args      # branch on differing args
    python -m forkpoint analyze traces/ --fail-under 0.8   # CI gate (exit 1 if lower)

The ``--fail-under`` gate is what makes forkpoint usable in CI: run your agent N
times on a fixed task, collect the traces, and fail the build if behavioral
stability drops below your threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .analyze import analyze
from .report import render_report
from .trace import TraceError, load_traces
from .tree import build_tree

__all__ = ["main", "build_parser"]


def _ensure_utf8_streams() -> None:
    """Make stdout/stderr UTF-8 so the box-drawing report never crashes on Windows.

    Legacy consoles default to cp1252, which cannot encode the tree glyphs. We
    reconfigure to UTF-8 and fall back to backslash-escaping anything that still
    cannot be rendered, so output degrades gracefully instead of raising.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):  # pragma: no cover - platform-dependent
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forkpoint",
        description="Localize where AI agents fork across repeated runs of the same task.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    an = sub.add_parser("analyze", help="analyze a set of same-task traces")
    an.add_argument("paths", nargs="+", help="trace files and/or directories of *.json traces")
    an.add_argument("--json", action="store_true", help="emit the analysis as JSON")
    an.add_argument(
        "--strict-args",
        action="store_true",
        help="treat differing tool arguments as a fork (default: branch on tool name only)",
    )
    an.add_argument(
        "--fail-under",
        type=float,
        metavar="SCORE",
        default=None,
        help="exit 1 if the stability score is below SCORE (0.0-1.0); for CI gating",
    )
    return parser


def _run_analyze(args: argparse.Namespace) -> int:
    if args.fail_under is not None and not 0.0 <= args.fail_under <= 1.0:
        print("error: --fail-under must be between 0.0 and 1.0", file=sys.stderr)
        return 2
    try:
        trajectories = load_traces(args.paths)
    except TraceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if len(trajectories) == 1:
        print(
            "warning: only one trace supplied — behavioral analysis needs >= 2 runs "
            "of the same task to be meaningful.",
            file=sys.stderr,
        )

    analysis = analyze(trajectories, include_args=args.strict_args)

    if args.json:
        print(json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False))
    else:
        root = build_tree(trajectories, include_args=args.strict_args)
        print(render_report(analysis, root))

    if args.fail_under is not None and analysis.stability_score < args.fail_under:
        print(
            f"\nFAIL: stability {analysis.stability_score:.3f} < threshold {args.fail_under:.3f}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    _ensure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "analyze":
        return _run_analyze(args)
    parser.error(f"unknown command: {args.command}")  # pragma: no cover
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
