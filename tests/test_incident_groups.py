import numpy as np
from incident_groups import LEVELS, Context, solve
from propose_bundle_graphs import Search


def test_nested_contexts_allow_recombination_at_distinct_levels():
    s = Search(
        [("a",), ("b",), ("a", "b")],
        [
            [(), (1, 0, 0), (0, 1, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),), ((0, 0, 1),), ((1, 0, 0),)],
        ],
    )
    target = ({"x": 3, "y": 3}, [(("x", 0), ("y", 0), 0)])
    for ids, permitted in (([1, 4, 6], 3), ([1, 4, 7], 2), ([2, 4, 8], 1)):
        for j, k in enumerate(LEVELS):
            ctx = Context(s, np.array([[1, 4, 6]]), k)
            keep = np.array(ids)
            assert (ctx.misses(keep) == 0) == (j < permitted)
            r = solve(ctx, keep, target)
            assert r["status"] == ("feasible" if j < permitted else "infeasible")


def test_joint_context_rejects_individually_seen_bundles():
    s = Search(
        [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")],
        [
            [(), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
            [(), (1, 0, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),)],
            [(), ((1, 0, 1),)],
        ],
    )
    truth = (
        {"x": 3, "y": 3, "z": 3},
        [(("x", 0), ("y", 0), 0), (("x", 1), ("z", 0), 1)],
    )
    train = np.array([[1, 5, 6, 9, 10], [2, 4, 7, 8, 11]])
    keep = np.array([3, 5, 7, 9, 11])
    for k in LEVELS:
        ctx = Context(s, train, k)
        assert ctx.misses(keep) == 1
        assert solve(ctx, s.ind, truth)["status"] == "infeasible"
        ctx = Context(s, np.vstack([train, keep]), k)
        assert solve(ctx, s.ind, truth)["status"] == "feasible"
