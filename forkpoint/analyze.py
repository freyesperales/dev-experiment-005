"""Information-theoretic analysis of the behavior tree.

Turns a set of same-task trajectories into an actionable diagnosis:

* **path consistency** — fraction of runs on the single most common tool path.
* **primary fork** — the *shallowest* step at which runs first split, with the
  competing choices and their run counts. This operationalizes the 2026 research
  finding that divergence concentrates at specific early decision points.
* **divergence by depth** — normalized branch entropy at each step, so you can see
  whether an agent forks once early or stays turbulent throughout.
* **argument volatility** — for name-stable tools, which arguments actually vary.
* **stability score** — a documented composite in ``[0, 1]`` for CI gating.

Everything is deterministic and dependency-free; the same traces always yield the
same report.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .trace import Trajectory, _canonical
from .tree import END, BehaviorNode, build_tree, walk

__all__ = [
    "ForkChoice",
    "PrimaryFork",
    "DepthDivergence",
    "ArgumentVolatility",
    "Analysis",
    "analyze",
    "shannon_entropy",
]

# Composite weighting for the headline stability score. Path shape dominates because
# taking a different tool sequence is a bigger behavioral change than jittering an
# argument on an otherwise identical path. Both raw components are always reported.
_PATH_WEIGHT = 0.7
_ARG_WEIGHT = 0.3


def shannon_entropy(counts: list[int]) -> float:
    """Shannon entropy (bits) of a categorical distribution given raw counts."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        entropy -= p * math.log2(p)
    return entropy


def _normalized_entropy(counts: list[int]) -> float:
    """Entropy scaled to ``[0, 1]`` by the maximum for the observed category count."""
    k = sum(1 for c in counts if c > 0)
    if k <= 1:
        return 0.0
    return shannon_entropy(counts) / math.log2(k)


def _pretty_sig(sig: str) -> str:
    return "⟨end⟩" if sig == END else sig


@dataclass(frozen=True)
class ForkChoice:
    """One branch out of a fork: the continuation signature and how many runs took it."""

    choice: str
    runs: int


@dataclass(frozen=True)
class PrimaryFork:
    """The earliest, most significant divergence point in the behavior tree."""

    step: int  # 1-indexed: runs agree through step-1 tool calls, then split choosing step
    runs_reaching: int
    normalized_entropy: float
    choices: tuple[ForkChoice, ...]
    prefix: tuple[str, ...]  # the shared tool path leading into the fork


@dataclass(frozen=True)
class DepthDivergence:
    """Aggregate divergence at a given tool-call depth across all branch nodes."""

    step: int
    normalized_entropy: float
    runs_reaching: int
    distinct_continuations: int


@dataclass(frozen=True)
class ArgumentVolatility:
    """How much a single tool's arguments vary across all of its invocations."""

    tool: str
    invocations: int
    stability: float  # 1.0 == identical args every call
    volatile_args: tuple[str, ...]  # argument paths that varied, most-variable first


@dataclass
class Analysis:
    """The full diagnosis for a set of same-task traces."""

    num_runs: int
    total_steps: int
    distinct_paths: int
    path_consistency: float
    modal_path: tuple[str, ...]
    modal_path_runs: int
    argument_stability: float
    stability_score: float
    primary_fork: PrimaryFork | None
    divergence_by_depth: list[DepthDivergence] = field(default_factory=list)
    argument_volatility: list[ArgumentVolatility] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view for ``--json`` output and downstream tooling."""
        fork: dict[str, Any] | None = None
        if self.primary_fork is not None:
            fork = {
                "step": self.primary_fork.step,
                "runs_reaching": self.primary_fork.runs_reaching,
                "normalized_entropy": round(self.primary_fork.normalized_entropy, 4),
                "prefix": list(self.primary_fork.prefix),
                "choices": [
                    {"choice": _pretty_sig(c.choice), "runs": c.runs}
                    for c in self.primary_fork.choices
                ],
            }
        return {
            "num_runs": self.num_runs,
            "total_steps": self.total_steps,
            "distinct_paths": self.distinct_paths,
            "path_consistency": round(self.path_consistency, 4),
            "modal_path": list(self.modal_path),
            "modal_path_runs": self.modal_path_runs,
            "argument_stability": round(self.argument_stability, 4),
            "stability_score": round(self.stability_score, 4),
            "primary_fork": fork,
            "divergence_by_depth": [
                {
                    "step": d.step,
                    "normalized_entropy": round(d.normalized_entropy, 4),
                    "runs_reaching": d.runs_reaching,
                    "distinct_continuations": d.distinct_continuations,
                }
                for d in self.divergence_by_depth
            ],
            "argument_volatility": [
                {
                    "tool": a.tool,
                    "invocations": a.invocations,
                    "stability": round(a.stability, 4),
                    "volatile_args": list(a.volatile_args),
                }
                for a in self.argument_volatility
            ],
        }


def _find_primary_fork(root: BehaviorNode) -> PrimaryFork | None:
    """The shallowest branching node; ties broken by most runs, then most entropy.

    Also records the shared tool-path prefix into the fork by tracing parents.
    """
    parents: dict[int, tuple[BehaviorNode, str]] = {}  # id(child) -> (parent, sig)
    best: BehaviorNode | None = None
    for node in walk(root):
        for sig, child in node.children.items():
            parents[id(child)] = (node, sig)
        if not node.is_branch:
            continue
        if best is None:
            best = node
            continue
        if node.depth != best.depth:
            continue  # walk() is shallowest-first, so a deeper node never wins
        cur = (node.count, _normalized_entropy(list(node.child_counts().values())))
        rival = (best.count, _normalized_entropy(list(best.child_counts().values())))
        if cur > rival:
            best = node

    if best is None:
        return None

    # Reconstruct the shared prefix of tool signatures leading into the fork.
    prefix: list[str] = []
    cursor = best
    while id(cursor) in parents:
        parent, sig = parents[id(cursor)]
        prefix.append(sig)
        cursor = parent
    prefix.reverse()

    counts = best.child_counts()
    choices = tuple(
        ForkChoice(choice=sig, runs=n)
        for sig, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return PrimaryFork(
        step=best.depth + 1,
        runs_reaching=best.count,
        normalized_entropy=_normalized_entropy(list(counts.values())),
        choices=choices,
        prefix=tuple(prefix),
    )


def _divergence_by_depth(root: BehaviorNode) -> list[DepthDivergence]:
    """Pool every branch node by depth and report its aggregate divergence."""
    by_depth: dict[int, list[BehaviorNode]] = defaultdict(list)
    for node in walk(root):
        if node.is_branch:
            by_depth[node.depth].append(node)

    rows: list[DepthDivergence] = []
    for depth in sorted(by_depth):
        nodes = by_depth[depth]
        runs_reaching = sum(n.count for n in nodes)
        # Runs-weighted mean of each branch node's normalized entropy.
        weighted = sum(
            n.count * _normalized_entropy(list(n.child_counts().values())) for n in nodes
        )
        distinct = sum(len(n.children) for n in nodes)
        rows.append(
            DepthDivergence(
                step=depth + 1,
                normalized_entropy=weighted / runs_reaching if runs_reaching else 0.0,
                runs_reaching=runs_reaching,
                distinct_continuations=distinct,
            )
        )
    return rows


def _argument_volatility(trajectories: list[Trajectory]) -> tuple[list[ArgumentVolatility], float]:
    """Per-tool argument stability, plus a single corpus-wide argument-stability number.

    For each tool, arguments from every invocation are flattened to dotted paths and
    the value distribution per path is scored by normalized entropy. A tool's
    stability is ``1 - mean(path entropy)``; the corpus number is the
    invocation-weighted mean across tools.
    """
    per_tool_values: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    per_tool_calls: Counter[str] = Counter()
    for traj in trajectories:
        for step in traj.steps:
            per_tool_calls[step.tool] += 1
            flat = _flatten(step.arguments)
            if not flat:
                # Record an explicit empty marker so "sometimes has args, sometimes not"
                # still shows up as volatility.
                per_tool_values[step.tool]["∅"].append("∅")
                continue
            for path, value in flat.items():
                per_tool_values[step.tool][path].append(value)

    results: list[ArgumentVolatility] = []
    weighted_stability = 0.0
    total_calls = 0
    for tool in sorted(per_tool_values):
        calls = per_tool_calls[tool]
        paths = per_tool_values[tool]
        path_scores: dict[str, float] = {}
        for path, values in paths.items():
            counts = list(Counter(values).values())
            # Missing observations (arg present in some calls, absent in others) count
            # as their own category so partial presence reads as volatility.
            missing = calls - len(values)
            if missing > 0:
                counts.append(missing)
            path_scores[path] = _normalized_entropy(counts)
        mean_entropy = sum(path_scores.values()) / len(path_scores) if path_scores else 0.0
        stability = 1.0 - mean_entropy
        volatile = tuple(
            p for p, s in sorted(path_scores.items(), key=lambda kv: (-kv[1], kv[0])) if s > 1e-9
        )
        results.append(
            ArgumentVolatility(
                tool=tool,
                invocations=calls,
                stability=stability,
                volatile_args=volatile,
            )
        )
        weighted_stability += stability * calls
        total_calls += calls

    corpus = weighted_stability / total_calls if total_calls else 1.0
    # Surface the most volatile tools first.
    results.sort(key=lambda a: (a.stability, a.tool))
    return results, corpus


def _flatten(obj: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested args into ``{dotted.path: canonical_value}`` leaves."""
    out: dict[str, str] = {}
    if isinstance(obj, dict):
        if not obj:
            out[prefix or "∅"] = "{}"
        for k in sorted(obj, key=str):
            child = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(obj[k], child))
    elif isinstance(obj, list):
        # Treat the whole list as one leaf value; order matters for tool args.
        out[prefix or "[]"] = _canonical(obj)
    else:
        out[prefix or "_"] = _canonical(obj)
    return out


def analyze(trajectories: list[Trajectory], *, include_args: bool = False) -> Analysis:
    """Run the full behavioral analysis over a set of same-task trajectories."""
    if not trajectories:
        raise ValueError("analyze() requires at least one trajectory")

    root = build_tree(trajectories, include_args=include_args)

    paths = Counter(t.tool_path() for t in trajectories)
    modal_path, modal_runs = paths.most_common(1)[0]
    num_runs = len(trajectories)
    path_consistency = modal_runs / num_runs

    arg_vol, arg_stability = _argument_volatility(trajectories)
    stability_score = _PATH_WEIGHT * path_consistency + _ARG_WEIGHT * arg_stability

    return Analysis(
        num_runs=num_runs,
        total_steps=sum(len(t) for t in trajectories),
        distinct_paths=len(paths),
        path_consistency=path_consistency,
        modal_path=modal_path,
        modal_path_runs=modal_runs,
        argument_stability=arg_stability,
        stability_score=stability_score,
        primary_fork=_find_primary_fork(root),
        divergence_by_depth=_divergence_by_depth(root),
        argument_volatility=arg_vol,
    )
