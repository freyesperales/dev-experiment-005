"""Tests for the behavior tree (prefix trie)."""

from __future__ import annotations

from forkpoint.trace import Step, Trajectory
from forkpoint.tree import END, build_tree, walk


def traj(*tools: str, args: dict | None = None) -> Trajectory:
    return Trajectory(steps=tuple(Step(t, args or {}) for t in tools))


def test_shared_prefix_merges() -> None:
    root = build_tree([traj("a", "b"), traj("a", "c")])
    assert root.count == 2
    a = root.children["a"]
    assert a.count == 2  # shared prefix merged
    assert set(a.children) == {"b", "c"}
    assert a.is_branch


def test_root_branch_when_first_step_differs() -> None:
    root = build_tree([traj("a"), traj("b")])
    assert root.is_branch
    assert set(root.children) == {"a", "b"}


def test_end_marker_added() -> None:
    root = build_tree([traj("a")])
    a = root.children["a"]
    assert END in a.children
    assert a.children[END].count == 1


def test_early_stop_registers_as_branch() -> None:
    # One run stops after "a"; the other continues to "b". The node after "a" must
    # branch between END and "b".
    root = build_tree([traj("a"), traj("a", "b")])
    a = root.children["a"]
    assert a.is_branch
    assert set(a.children) == {END, "b"}
    assert a.children[END].count == 1
    assert a.children["b"].count == 1


def test_include_args_forks_on_arguments() -> None:
    t1 = Trajectory(steps=(Step("search", {"q": "x"}),))
    t2 = Trajectory(steps=(Step("search", {"q": "y"}),))
    lenient = build_tree([t1, t2], include_args=False)
    assert not lenient.is_branch  # same tool name -> merged
    strict = build_tree([t1, t2], include_args=True)
    assert strict.is_branch  # different args -> forked


def test_depth_assignment() -> None:
    root = build_tree([traj("a", "b", "c")])
    assert root.depth == 0
    assert root.children["a"].depth == 1
    assert root.children["a"].children["b"].depth == 2


def test_walk_is_breadth_first() -> None:
    root = build_tree([traj("a", "b"), traj("a", "c")])
    depths = [n.depth for n in walk(root)]
    assert depths == sorted(depths)  # shallowest first
