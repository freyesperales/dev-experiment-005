"""Tests for the analysis engine."""

from __future__ import annotations

import math

import pytest

from forkpoint.analyze import analyze, shannon_entropy
from forkpoint.trace import Step, Trajectory


def traj(tools_and_args: list[tuple[str, dict]]) -> Trajectory:
    return Trajectory(steps=tuple(Step(t, a) for t, a in tools_and_args))


def simple(*tools: str) -> Trajectory:
    return Trajectory(steps=tuple(Step(t, {}) for t in tools))


def test_shannon_entropy_uniform() -> None:
    assert shannon_entropy([1, 1]) == pytest.approx(1.0)
    assert shannon_entropy([1, 1, 1, 1]) == pytest.approx(2.0)


def test_shannon_entropy_degenerate() -> None:
    assert shannon_entropy([5]) == 0.0
    assert shannon_entropy([]) == 0.0
    assert shannon_entropy([0, 0]) == 0.0


def test_identical_runs_are_perfectly_stable() -> None:
    runs = [simple("a", "b", "finish") for _ in range(5)]
    a = analyze(runs)
    assert a.path_consistency == 1.0
    assert a.distinct_paths == 1
    assert a.stability_score == pytest.approx(1.0)
    assert a.primary_fork is None


def test_primary_fork_at_step_two() -> None:
    # 4 runs go a->b->finish, 2 runs go a->c->finish. They agree on step 1 (a),
    # then fork at step 2. Mirrors the arXiv "69% diverge at step 2" finding.
    runs = [simple("a", "b", "finish") for _ in range(4)]
    runs += [simple("a", "c", "finish") for _ in range(2)]
    a = analyze(runs)

    assert a.primary_fork is not None
    fork = a.primary_fork
    assert fork.step == 2
    assert fork.prefix == ("a",)
    assert fork.runs_reaching == 6
    # choices sorted by run count desc: b (4) then c (2)
    assert fork.choices[0].choice == "b" and fork.choices[0].runs == 4
    assert fork.choices[1].choice == "c" and fork.choices[1].runs == 2
    # normalized entropy of [4,2] over 2 categories
    expected = shannon_entropy([4, 2]) / math.log2(2)
    assert fork.normalized_entropy == pytest.approx(expected)

    assert a.path_consistency == pytest.approx(4 / 6)
    assert a.distinct_paths == 2
    assert a.modal_path == ("a", "b", "finish")


def test_fork_at_first_step_has_empty_prefix() -> None:
    runs = [simple("a"), simple("b")]
    a = analyze(runs)
    assert a.primary_fork is not None
    assert a.primary_fork.step == 1
    assert a.primary_fork.prefix == ()


def test_divergence_by_depth_reports_each_branch_step() -> None:
    runs = [simple("a", "b"), simple("a", "c"), simple("a", "b", "d")]
    a = analyze(runs)
    steps = {d.step for d in a.divergence_by_depth}
    # forks at step 2 (b vs c) and step 3 (finish/end vs d)
    assert 2 in steps
    for d in a.divergence_by_depth:
        assert 0.0 <= d.normalized_entropy <= 1.0


def test_argument_volatility_detects_unstable_arg() -> None:
    runs = [
        traj([("search", {"q": "x"}), ("finish", {})]),
        traj([("search", {"q": "y"}), ("finish", {})]),
        traj([("search", {"q": "z"}), ("finish", {})]),
    ]
    a = analyze(runs)
    search = next(v for v in a.argument_volatility if v.tool == "search")
    assert "q" in search.volatile_args
    assert search.stability < 1.0
    finish = next(v for v in a.argument_volatility if v.tool == "finish")
    assert finish.stability == pytest.approx(1.0)  # always empty args -> stable


def test_argument_volatility_partial_presence() -> None:
    # 'q' present in 2 of 3 calls -> counts as volatile via the missing category.
    runs = [
        traj([("search", {"q": "x"})]),
        traj([("search", {"q": "x"})]),
        traj([("search", {})]),
    ]
    a = analyze(runs)
    search = next(v for v in a.argument_volatility if v.tool == "search")
    assert search.stability < 1.0


def test_stability_score_composite() -> None:
    # path_consistency=0.5, args fully stable -> 0.7*0.5 + 0.3*1.0 = 0.65
    runs = [simple("a"), simple("b")]
    a = analyze(runs)
    assert a.stability_score == pytest.approx(0.7 * 0.5 + 0.3 * 1.0)


def test_to_dict_roundtrips_json_types() -> None:
    import json

    runs = [simple("a", "b"), simple("a", "c")]
    d = analyze(runs).to_dict()
    # Must be JSON-serializable and contain the headline fields.
    encoded = json.loads(json.dumps(d))
    assert encoded["num_runs"] == 2
    assert encoded["primary_fork"]["step"] == 2
    assert "stability_score" in encoded


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one trajectory"):
        analyze([])
