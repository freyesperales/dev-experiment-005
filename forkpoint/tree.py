"""The behavior tree: a prefix trie over agent trajectories.

Every trace of the same task is inserted as a path from the root. Shared prefixes
collapse into shared nodes, so a node with more than one child is exactly a point
where runs *diverged*. End-of-trajectory is modelled as a synthetic ``END`` child
so that "some runs stopped here while others kept going" registers as a divergence
just like a differing tool choice.

Node ``depth`` counts tool calls already taken to reach it (root = 0). A branching
node at depth ``d`` therefore means the agent forked when choosing its ``d + 1``-th
step; that ``d + 1`` is the human-facing "fork step".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .trace import Trajectory

__all__ = ["BehaviorNode", "END", "build_tree"]

# Sentinel child key marking the end of a trajectory. The control-character prefix
# keeps it from colliding with any real tool signature.
END = "\x03END"


@dataclass
class BehaviorNode:
    """A node in the behavior tree.

    ``key`` is the step signature taken to enter this node (``"<root>"`` for the
    root, :data:`END` for terminal markers). ``count`` is how many runs pass
    through. ``children`` maps the next step signature to the child node.
    """

    key: str
    depth: int
    count: int = 0
    children: dict[str, "BehaviorNode"] = field(default_factory=dict)

    @property
    def is_branch(self) -> bool:
        """True when runs reaching this node take more than one continuation."""
        return len(self.children) > 1

    @property
    def is_terminal_marker(self) -> bool:
        return self.key == END

    def child_counts(self) -> dict[str, int]:
        """Continuation signature -> number of runs taking it (weights branches)."""
        return {sig: child.count for sig, child in self.children.items()}


def build_tree(trajectories: list[Trajectory], *, include_args: bool = False) -> BehaviorNode:
    """Insert every trajectory into a shared prefix trie and return the root.

    ``include_args=True`` folds canonicalized arguments into each step signature,
    so same-tool/different-argument calls branch instead of merging.
    """
    root = BehaviorNode(key="<root>", depth=0)
    for traj in trajectories:
        node = root
        node.count += 1
        for step in traj.steps:
            sig = step.signature(include_args=include_args)
            child = node.children.get(sig)
            if child is None:
                child = BehaviorNode(key=sig, depth=node.depth + 1)
                node.children[sig] = child
            child.count += 1
            node = child
        # Mark the end of this run so early-stopping counts as a real branch.
        end = node.children.get(END)
        if end is None:
            end = BehaviorNode(key=END, depth=node.depth + 1)
            node.children[END] = end
        end.count += 1
    return root


def walk(root: BehaviorNode) -> list[BehaviorNode]:
    """Breadth-first list of nodes, shallowest first (deterministic order)."""
    order: list[BehaviorNode] = []
    frontier = [root]
    while frontier:
        node = frontier.pop(0)
        order.append(node)
        frontier.extend(node.children[sig] for sig in sorted(node.children))
    return order
