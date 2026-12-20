from itertools import product

import numpy as np

from experiments.structure.seam_domains import optimize
from sewable.check.seamline import seam_line_residual


def brute(lengths, ops):
    def cost(y):
        return max(
            seam_line_residual(
                op[0], *(lengths[i][y[i], k] for i, k in op[1:3]), *op[3:]
            )
            for op in ops
        )

    return min(
        cost(dict(zip(lengths, row, strict=True)))
        for row in product(*(range(len(v)) for v in lengths.values()))
    )


def test_odd_cycle_has_no_joint_match():
    x = {k: np.array([[10.0, 20.0], [20.0, 10.0]]) for k in "abc"}
    ops = [["seam_equal", (a, 1), (b, 0)] for a, b in ("ab", "bc", "ca")]
    z = optimize(x, ops)
    assert z["local"] == z["block"] == 0 and z["joint"] == 10
    x["c"] = np.array([[10.0, 10.0]])
    assert optimize(x, ops)["joint"] == 0


def test_parallel_and_same_panel_must_share_a_choice():
    a = {"x": np.array([[10.0, 20.0], [20.0, 10.0]]), "y": np.array([[10.0, 10.0]])}
    ops = [["seam_equal", ("x", k), ("y", k)] for k in range(2)]
    z = optimize(a, ops)
    assert z["local"] == 0 and z["block"] == z["joint"] == 10
    s = optimize(a, [["seam_equal", ("x", 0), ("x", 1)]])
    assert s["local"] == 10 and s["impossible"] == 1


def test_exact_bottleneck_against_independent_exhaustion():
    r = np.random.default_rng(42)
    for _ in range(24):
        x = {
            k: r.integers(10, 61, size=(r.integers(1, 5), 5)).astype(float)
            for k in "abcde"
        }
        ops = [
            ["ease", ("a", 0), ("b", 1), 0.1],
            ["gather", ("b", 2), ("a", 1), 1.35],
            ["seam_equal", ("a", 3), ("c", 2)],
            ["gather", ("d", 0), ("d", 1), 1.15],
            ["ease", ("c", 1), ("b", 0), 0.2],
            ["seam_equal", ("a", 4), ("d", 3)],
        ]
        z = optimize(x, ops)
        assert z["local"] <= z["block"] <= z["joint"] == brute(x, ops)
