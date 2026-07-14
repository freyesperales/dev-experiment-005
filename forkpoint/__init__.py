"""forkpoint — localize where AI agents fork across repeated runs of the same task.

forkpoint is a deterministic, dependency-free analyzer for agent execution traces.
Given several traces of the *same task* (OpenTelemetry gen_ai spans or a compact
native format), it builds a behavior tree and pinpoints the primary fork step, the
competing tool choices, per-step divergence entropy, and argument volatility.
"""

from __future__ import annotations

from .analyze import (
    Analysis,
    ArgumentVolatility,
    DepthDivergence,
    ForkChoice,
    PrimaryFork,
    analyze,
    shannon_entropy,
)
from .trace import Step, TraceError, Trajectory, load_trace, load_traces
from .tree import BehaviorNode, build_tree

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "analyze",
    "shannon_entropy",
    "Analysis",
    "ArgumentVolatility",
    "DepthDivergence",
    "ForkChoice",
    "PrimaryFork",
    "Step",
    "Trajectory",
    "TraceError",
    "load_trace",
    "load_traces",
    "BehaviorNode",
    "build_tree",
]
