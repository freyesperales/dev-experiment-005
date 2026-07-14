"""Human-readable rendering: a summary block plus an ASCII behavior tree.

The tree makes the fork structure legible at a glance — each line shows a tool
signature, how many runs took it, and the share of the parent's runs, with the
primary fork flagged.
"""

from __future__ import annotations

from .analyze import Analysis
from .tree import END, BehaviorNode

__all__ = ["render_report", "render_tree"]


def _bar(fraction: float, width: int = 12) -> str:
    filled = round(fraction * width)
    return "█" * filled + "·" * (width - filled)


def _sig(sig: str) -> str:
    return "⟨end⟩" if sig == END else sig


def render_tree(root: BehaviorNode, fork_step: int | None) -> str:
    """Render the behavior trie as an indented tree with run counts and shares."""
    lines: list[str] = [f"◆ root  ({root.count} run{'s' if root.count != 1 else ''})"]

    def recurse(node: BehaviorNode, prefix: str) -> None:
        children = sorted(node.children.values(), key=lambda c: (-c.count, c.key))
        for i, child in enumerate(children):
            last = i == len(children) - 1
            elbow = "└─ " if last else "├─ "
            share = child.count / node.count if node.count else 0.0
            marker = ""
            if node.is_branch and node.depth + 1 == fork_step and node.depth >= 0:
                marker = "  ⚠ FORK" if i == 0 else ""
            label = _sig(child.key)
            lines.append(
                f"{prefix}{elbow}{label}  [{child.count}] {_bar(share)} {share * 100:4.0f}%{marker}"
            )
            extension = "   " if last else "│  "
            recurse(child, prefix + extension)

    recurse(root, "")
    return "\n".join(lines)


def render_report(analysis: Analysis, root: BehaviorNode, *, title: str = "forkpoint") -> str:
    """Assemble the full text report for the CLI."""
    a = analysis
    out: list[str] = []
    out.append(f"{title} — agent behavioral fork analysis")
    out.append("=" * 52)
    out.append(f"runs analyzed        : {a.num_runs}")
    out.append(f"distinct tool paths  : {a.distinct_paths}")
    out.append(f"path consistency     : {a.path_consistency * 100:5.1f}%  "
               f"({a.modal_path_runs}/{a.num_runs} on the modal path)")
    out.append(f"argument stability   : {a.argument_stability * 100:5.1f}%")
    out.append(f"STABILITY SCORE      : {a.stability_score:.3f}  "
               f"{_verdict(a.stability_score)}")
    out.append("")

    if a.primary_fork is None:
        out.append("primary fork         : none — every run took an identical tool path")
    else:
        pf = a.primary_fork
        out.append(f"PRIMARY FORK at step {pf.step}  "
                   f"(reached by {pf.runs_reaching}/{a.num_runs} runs, "
                   f"norm. entropy {pf.normalized_entropy:.2f})")
        if pf.prefix:
            shared = " → ".join(_sig(s) for s in pf.prefix)
            out.append(f"  runs agree through  : {shared}")
        else:
            out.append("  runs agree through  : (nothing — they split on the very first call)")
        out.append("  competing choices   :")
        for c in pf.choices:
            out.append(f"    • {_sig(c.choice):<28} {c.runs} run(s)")
    out.append("")

    if a.divergence_by_depth:
        out.append("divergence by step:")
        for d in a.divergence_by_depth:
            out.append(
                f"  step {d.step:>2}  entropy {d.normalized_entropy:.2f} "
                f"{_bar(d.normalized_entropy, 10)}  "
                f"({d.runs_reaching} runs, {d.distinct_continuations} continuations)"
            )
        out.append("")

    volatile = [v for v in a.argument_volatility if v.volatile_args]
    if volatile:
        out.append("argument volatility (least stable first):")
        for v in volatile:
            args = ", ".join(v.volatile_args[:6])
            more = "" if len(v.volatile_args) <= 6 else f", +{len(v.volatile_args) - 6} more"
            out.append(f"  {v.tool:<20} stability {v.stability * 100:4.0f}%  "
                       f"[{v.invocations} calls]  varies: {args}{more}")
        out.append("")

    out.append("behavior tree:")
    fork_step = a.primary_fork.step if a.primary_fork else None
    out.append(render_tree(root, fork_step))
    return "\n".join(out)


def _verdict(score: float) -> str:
    if score >= 0.95:
        return "(stable)"
    if score >= 0.8:
        return "(minor drift)"
    if score >= 0.6:
        return "(unstable)"
    return "(highly non-deterministic)"
