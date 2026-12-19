import numpy as np
from fixed_reader_limit import common, failure
from scipy.optimize import linprog

from tests.test_plan_evidence_tables import read


def test_common_point_needed():
    low = ["gather", None, None, 1.1]
    high = ["gather", None, None, 1.3]
    x, y = (100, 130), (65, 125)
    assert all(common(x, y, [op]) for op in (low, high))
    assert not common(x, y, [low, high])
    assert common((30, 40), (20, 45), [low, high])


def test_intersection_agrees_with_independent_linear_program():
    rng = np.random.default_rng(42)
    for kind in ("seam_equal", "ease", "gather"):
        for _ in range(40):
            x, y = np.sort(rng.uniform(1, 200, (2, 2)), axis=1)
            ops = []
            rows = []
            for amount in rng.uniform(0.02, 0.45, 2):
                val = 1 + amount if kind == "gather" else amount
                ops.append([kind, None, None, val])
                if kind == "seam_equal":
                    rows.extend([[1, -1], [-1, 1]])
                elif kind == "ease":
                    rows.extend([[1 / (1 + val), -1], [-1, 1]])
                else:
                    rows.extend([[1 / val, -1], [-1 / val, 1]])
            result = linprog(
                [0, 0], A_ub=rows, b_ub=[3] * 4, bounds=[x, y], method="highs"
            )
            assert result.status in (0, 2)
            assert common(x, y, ops, h=3) == result.success


def test_partition_priority():
    flags = {"joint": 0, "full_rule": 1, "own": 1, "t2": 1, "over": 0, "t1_fail": 0}
    assert failure(flags) == "rematch"
    assert failure(dict(flags, over=1, t1_fail=1)) == "reference"
    assert failure(dict(flags, t1_fail=1)) == "cut"
    assert failure(dict(flags, own=0, t2=0)) == "execution"


def test_necessary_conditions():
    rows = read("fixed_reader_limits")
    assert len(rows) == 4
    d = {(r["arm"], r["support"]): r for r in read("paired8_domains_scores")}
    link = {
        r["arm"]: r["interval"]
        for r in read("reach8_changes")
        if r["support"] == r["stage"] == "all"
    }
    for r in rows:
        assert r["n"] == 500
        assert r["both_possible"] <= min(
            r["reference_possible"], r["estimate_possible"]
        )
        assert r["joint"] <= min(r["verified"], r["full_rule"])
        assert (
            sum(
                r[k]
                for k in (
                    "blocked",
                    "instruction",
                    "execution",
                    "t2",
                    "reference",
                    "cut",
                    "rematch",
                    "joint",
                )
            )
            == r["complete"]
        )
        count = r["both_possible" if r["given"] == "roles" else "reference_possible"]
        assert r["complete"] - r["blocked"] == count
        if r["given"] == "all":
            assert r["full_rule"] == r["complete"]
            assert r["verified"] == r["joint"]
        b = d[r["drawing"], "all"]
        assert b["complete"] == r["complete"]
        assert b["address_pass"] - r["reference_possible"] == link[r["drawing"]]


def test_interventions_against_frozen_controls():
    rows = read("fixed_reader_changes")
    ceilings = {
        (r["drawing"], r["given"]): r["joint"] for r in read("fixed_reader_limits")
    }
    controls = {
        r["method"]: r for r in read("continued_roles_scores") if r["group"] == "all"
    }
    keys = {
        ("geometry", "model"): "C",
        ("geometry", "lookup"): "G",
        ("program", "model"): "E",
        ("program", "lookup"): "P",
    }
    assert len(rows) == 14
    for r in rows:
        arm, k, t = r["drawing"], r["control"], r["given"]
        assert r["baseline"] + r["gain"] - r["loss"] == r["joint"]
        if k == "roles":
            assert r["baseline"] == ceilings[arm, "roles"]
        else:
            c = controls[keys[arm, k]]
            assert r["baseline"] == c["joint"]
            assert r["complete"] == c["complete"]
        if t == "numbers":
            assert r["joint"] <= min(r["role_perfect"], ceilings[arm, "all"])
        else:
            assert r["joint"] == ceilings[arm, t]
        if t == "roles":
            assert r["loss"] == 0
