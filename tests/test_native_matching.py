import itertools

import numpy as np
from audit_native_matching import bound, feasible
from scipy.optimize import linprog

from tests.test_plan_evidence_tables import read


def test_interval_elimination_against_lp():
    rng = np.random.default_rng(1109)
    for _ in range(128):
        x, y = map(sorted, rng.uniform(0, 200, (2, 2)))
        lo, hi = rng.uniform(0.34, 1, 2)
        tol = 3.00001
        lp = linprog([0, 0], A_ub=[[lo, -1], [-hi, 1]], b_ub=[tol, tol], bounds=[x, y])
        assert feasible(x, y, lo, hi) == lp.success
    # Separate witnesses (x,y) can exist with no common pair.
    assert feasible((200, 200), (50, 205), 1, 1)
    assert feasible((200, 200), (50, 205), 0.9, 0.9)
    assert not feasible((200, 200), (50, 205), 1, 0.9)


def test_consistent_self_seam_orientation():
    a, b = ("A", 0), ("A", 1)
    x, y = ("B", 0), ("B", 1)
    truth = {(x, y): ("gather", x, 2.0, 100.0)}
    ops = [{(a, b): ["gather", b, a, 2.0]}, {(a, b): ["gather", a, b, 2.0]}]
    limits = {a: ((200, 200),) * 2, b: ((100, 100),) * 2}
    wrong, right = bound(ops, truth, limits)
    assert wrong["rotating"] == wrong["program"] == 0
    assert wrong["rotating_joint"] == wrong["fixed_joint"] == 1
    assert not any(right.values())


def test_leaf_and_parallel_assignments_against_enumeration():
    source = [(("S", i), ("L" + str(i // 2), i % 2)) for i in range(6)]
    target = [(("T", i), ("R" + str(i // 2), i % 2)) for i in range(6)]
    limits = {}
    amounts = [1.2, 1.3, 1.4, 1.5, 1.6, 1.7]
    for i, (a, b) in enumerate(source):
        limits[a] = ((100 * amounts[i],) * 2,) * 2
        limits[b] = ((100.0, 100.0),) * 2
    ops = {k: ["gather", *k, v] for k, v in zip(source, amounts, strict=True)}
    for perm in ((5, 4, 0, 1, 3, 2), (0, 2, 1, 4, 3, 5), (1, 4, 3, 2, 5, 0)):
        truth = {
            k: ("gather", k[0], amounts[v], 100.0)
            for k, v in zip(target, perm, strict=True)
        }
        (z,) = bound([ops], truth, limits)

        def mismatches(order, swap, perm=perm):
            return sum(
                perm[2 * order[i // 2] + (i % 2 ^ swap[i // 2])] != i for i in range(6)
            )

        best = min(
            mismatches(a, b)
            for a in itertools.permutations(range(3))
            for b in itertools.product(range(2), repeat=3)
        )
        assert set(z.values()) == {best}


def test_opportunity_denominators_and_nesting():
    first = read("nativemap_first")
    detail = read("nativemap_tests")
    assert len(first) == 18 and len(detail) == 108
    for r in first:
        assert r["n"] == sum(
            r[k]
            for k in (
                "panels",
                "stitches",
                "graph",
                "panel",
                "edge",
                "tied",
                "limited",
                "complete",
            )
        )
    for r in detail:
        (row,) = [
            t for t in first if all(t[k] == r[k] for k in ("support", "seed", "arm"))
        ]
        n = {
            "complete": row["complete"],
            "miss": row["n"] - row["complete"],
            "exact_miss": row["miss_exact"],
        }[r["part"]]
        assert r["cases"] == n
        assert (
            r["joint"]
            <= r["fixed_joint"]
            <= r["rotating_joint"]
            <= min(r["program"], r["rotating"])
            <= n
        )
        assert r["fixed_joint"] <= r["fixed"] <= r["rotating"] <= n
    for r in read("nativemap_unique"):
        assert (
            r["fixed_joint"]
            <= r["rotating_joint"]
            <= min(r["program"], r["rotating"])
            <= r["mapped"]
            <= r["missing"]
            <= r["n"]
        )
