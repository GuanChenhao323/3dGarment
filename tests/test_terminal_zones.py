"""Numerical and control checks for local endpoint corrections."""

import numpy as np

from experiments.assembly.terminal_zones import checks, fit, merge, resolve, tables


def test_weighted_proper_motion():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]], dtype=np.float32)
    inv = np.array([1.0, 1.0, 0.25, 1.0])
    target = x[:, [1, 2, 0]] + [2.0, 3.0, 4.0]
    q = fit(x, target, inv)
    assert q.dtype == x.dtype
    np.testing.assert_allclose(q, target, atol=1e-6)
    target[:, 0] *= -1
    q = fit(x, target, inv)
    assert np.linalg.det(q[1:] - q[0]) > 0
    np.testing.assert_allclose(
        np.average(q, 0, weights=1 / inv),
        np.average(target, 0, weights=1 / inv),
        atol=1e-6,
    )
    inv[0] = 0
    np.testing.assert_array_equal(fit(x, target, inv), x)


def test_zone_union_only_freezes_repeated_internal_hits():
    f = np.arange(12).reshape(-1, 3)
    z = merge([], f, {(0, 1), (1, 2), (0, 2)})
    assert z == [(frozenset(range(9)), False)]
    assert merge(z, f, {(1, 3)}) == [(frozenset(range(12)), False)]
    assert merge(z, f, {(0, 2)}) == [(frozenset(range(9)), True)]


def test_recheck_expands_across_new_neighbors():
    x = np.zeros((12, 3), dtype=np.float32)
    y = x + 1

    def hits(p):
        return {(1, 2)} if p[7, 0] else set()

    q, n, whole = resolve(
        "restore", x, y, np.ones(len(x)), np.arange(12).reshape(-1, 3), {(0, 1)}, hits
    )
    assert n == 2 and not whole
    np.testing.assert_array_equal(q[:9], x[:9])
    np.testing.assert_array_equal(q[9:], y[9:])
    assert np.all(y == 1)


def test_induced_chain_falls_back():
    f = np.arange(33).reshape(-1, 3)
    x = np.zeros((33, 3), dtype=np.float32)

    def hits(p):
        if not p.any():
            return set()
        j = int(np.flatnonzero(p[:, 0])[0]) // 3
        return {(j - 1, j)}

    q, n, whole = resolve("restore", x, x + 1, np.ones(len(x)), f, {(0, 1)}, hits)
    assert n == 8 and whole
    np.testing.assert_array_equal(q, x)


def test_all_clear_is_not_enough():
    def fake(gap, after, whole):
        return {
            "steps": [{"whole": whole, "moved": 1, "after": after, "before": 1}],
            "frames": [
                {"gap": gap, "peak": 15.0, "strain": 0.015, "depth": 2.0, "n": after}
            ],
        }

    a = fake(0.0, 1, 0)
    b = fake(0.1, 0, 0)
    assert all(checks(b, a).values())
    rows = [{"original": a, "restore": b, "rigid": b} for _ in range(6)]
    rows[0]["restore"] = fake(0.0, 0, 1)
    rows[1]["rigid"] = rows[2]["rigid"] = fake(0.101, 0, 0)
    original, restore, rigid = tables(rows)["terminal_zones.csv"]
    assert original["qualified"] == 0
    assert restore["qualified"] == 5 and not restore["eligible"]
    assert rigid["qualified"] == 4 and rigid["eligible"]
