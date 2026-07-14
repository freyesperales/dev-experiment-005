"""Generate the example trace corpus committed alongside forkpoint.

Six runs of a single HotpotQA-style comparison task
("Which magazine started first, Arthur's Magazine or First for Women?").
All runs agree on the first tool call and then fork at step 2 — the exact
pattern reported in *When Agents Disagree With Themselves* (arXiv:2602.11619),
where 69% of divergence lands on the second step, the first real query.

Runs are emitted as OpenTelemetry gen_ai spans (with a non-tool chat span mixed in,
and spans deliberately out of file order, to exercise the loader). Run once:

    python examples/generate_examples.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Each run: list of (tool, arguments, status). Non-tool reasoning spans are added
# automatically. Runs 1-4 take path [web_search, web_search, finish]; runs 5-6 fork
# to [web_search, wiki_lookup, finish].
RUNS: list[list[tuple[str, dict, str]]] = [
    [("web_search", {"query": "Arthur's Magazine"}, "ok"),
     ("web_search", {"query": "First for Women"}, "ok"),
     ("finish", {"answer": "Arthur's Magazine"}, "ok")],
    [("web_search", {"query": "Arthur's Magazine founded"}, "ok"),
     ("web_search", {"query": "First for Women founded"}, "ok"),
     ("finish", {"answer": "Arthur's Magazine"}, "ok")],
    [("web_search", {"query": "Arthur's Magazine"}, "ok"),
     ("web_search", {"query": "First for Women magazine"}, "ok"),
     ("finish", {"answer": "Arthur's Magazine"}, "ok")],
    [("web_search", {"query": "Arthur's Magazine history"}, "ok"),
     ("web_search", {"query": "First for Women"}, "ok"),
     ("finish", {"answer": "Arthur's Magazine"}, "ok")],
    [("web_search", {"query": "Arthur's Magazine"}, "ok"),
     ("wiki_lookup", {"title": "First for Women"}, "ok"),
     ("finish", {"answer": "Arthur's Magazine"}, "ok")],
    [("web_search", {"query": "Arthur's Magazine"}, "ok"),
     ("wiki_lookup", {"title": "Arthur's Magazine"}, "error"),
     ("finish", {"answer": "unknown"}, "ok")],
]


def make_span(kind: str, name: str, start: int, attributes: dict) -> dict:
    return {
        "name": name,
        "kind": kind,
        "start_time_unix_nano": start,
        "attributes": attributes,
    }


def build_run(steps: list[tuple[str, dict, str]]) -> dict:
    spans: list[dict] = []
    t = 1_000
    # A leading LLM/chat span that must be ignored by the tool-call extractor.
    spans.append(make_span("CLIENT", "chat gpt-agent", t, {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "agent-lm",
    }))
    for tool, args, status in steps:
        t += 100
        spans.append(make_span("INTERNAL", f"execute_tool {tool}", t, {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "gen_ai.tool.call.arguments": json.dumps(args),
            "gen_ai.tool.call.status": status,
        }))
    # Emit spans out of order to prove the loader sorts by start time.
    spans = list(reversed(spans))
    return {"task": "which-magazine-first", "spans": spans}


def main() -> None:
    for i, steps in enumerate(RUNS, start=1):
        doc = build_run(steps)
        out = HERE / f"run{i}.json"
        out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
