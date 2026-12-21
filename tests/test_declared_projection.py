import pytest

from experiments.structure.declared_projection import outcome, split


def test_partition():
    assert [split(*x) for x in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))] == [
        "incomplete",
        "role",
        "amount",
        "correct",
    ]
    with pytest.raises(ValueError):
        split(1, 0, 1)


def test_fail_order():
    x = {"valid": 1, "joint": 0, "over": 1, "t1_fail": 1, "stable_cut": 0}
    assert outcome(x, None) == outcome(x, 10.1) == "outside"
    assert outcome(x, 10.000001) == "residual"
    x.update(over=0)
    assert outcome(x, 10) == "cut"
    x.update(t1_fail=0)
    assert outcome(x, 10) == "rematch"
    x.update(stable_cut=1)
    assert outcome(x, 10) == "t2_only"
    assert outcome({"valid": 0, "joint": 0}, None) == "rejected"


def test_published_diagnosis():
    from experiments.structure.declared_projection import FAILS, SPLITS
    from tests.test_plan_evidence_tables import read

    scores = {(r["scope"], r["method"]): r for r in read("projection_scores")}
    causes = {r["scope"]: r for r in read("projection_causes")}
    assert sum(causes[k]["n"] for k in SPLITS) == 500
    assert (
        scores["incomplete", "program"] | {"method": "declared"}
        == scores["incomplete", "declared"]
    )
    for k, c in causes.items():
        a, b = scores[k, "program"], scores[k, "declared"]
        assert a["n"] == b["n"] == c["n"] == sum(c[v] for v in (*FAILS, "incomplete"))
        assert (
            c["passed"]
            == b["joint"]
            == c["attached"] + c["solve_gain"] - c["solve_loss"]
        )
        assert c["attached"] == a["verified"] == a["joint"] + c["attach_gain"]
        assert c["screen"] == c["passed"] + c["screen_failed"]
        assert b["peak_um"] <= 10000
        assert (
            a["over"] + a["fixed"] - a["harmed"] == b["over"] + b["fixed"] - b["harmed"]
        )
    for r in read("projection_pairs"):
        k = r["scope"]
        m = r["metric"]
        x, y = scores[k, "declared"], scores[k, "program"]
        if m.endswith("_ppm"):
            assert abs(r["delta_ppm"] - (x[m] - y[m])) <= 1
        else:
            assert r["increased"] - r["decreased"] == x[m] - y[m]
