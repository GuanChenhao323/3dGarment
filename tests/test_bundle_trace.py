import pytest
from trace_bundle_outcomes import ARMS, GATES, inspect, label, stage, tables


def test_gate_priority_and_no_credit_for_partial_match():
    raw = {"valid": 1, "complete": 1}
    post = {"valid": 1, "directed": 1, "t1_fail": 0, "t2": 1, "stable_cut": 1}
    assert stage(raw, post) == "verified"
    for k, expected in (
        ("stable_cut", "rematch"),
        ("t2", "seam"),
        ("t1_fail", "cut"),
        ("directed", "residual"),
        ("valid", "execution"),
    ):
        post[k] ^= 1
        assert stage(raw, post) == expected
    raw["complete"] = 0
    assert stage(raw, post) == "incomplete"
    raw["valid"] = 0
    assert stage(raw, post) == "generation"


def example(old, new, full, side):
    g, c, e = (
        {},
        {
            "claims": {
                "predicted": {"complete": 1, "full_rule": full, "full_side": side}
            }
        },
        {},
    )
    for arm in ARMS:
        ok = new if arm == "joint" else old
        g[arm] = {"incidence": ok, "exact": ok}
        for policy in ("raw", "equal", "predicted", "declared"):
            hit = 1 if policy == "declared" else ok
            rule = full if policy == "predicted" else int(policy == "declared")
            e[arm + "_" + policy] = {
                "valid": 1,
                "complete": 1,
                "directed": hit,
                "t1_fail": 0,
                "stable_cut": hit,
                "t2": hit,
                "strict": hit,
                "verified": hit,
                "exact_verified": ok * hit,
                "own": hit,
                "full_rule": rule,
                "joint": hit * rule,
            }
    return {"results": g}, c, {"results": e}


def test_gains_and_losses_do_not_cancel_in_joint_strata():
    rows = [inspect(*example(*x)) for x in [(1, 0, 0, 1), (0, 1, 1, 1), (0, 0, 0, 0)]]
    assert [r["stratum"] for r in rows] == ["amount", "correct", "role"]
    out = tables(rows)
    assert all(sum(r[k] for k in GATES) == 3 for r in out["gates.csv"])
    paths = {
        r["support"]: r
        for r in out["paths.csv"]
        if r["control"] == "fixed" and r["metric"] == "exact"
    }
    assert paths["all"]["verified_gain"] == paths["all"]["verified_loss"] == 1
    assert paths["gain"]["joint_gain"] == 1
    assert paths["loss"]["joint_loss"] == 0
    assert paths["both"]["n"] == 0
    oracle = {r["support"]: r for r in out["oracle.csv"]}
    assert oracle["amount"]["verified_gain"] == 1
    assert oracle["role"]["exact_verified_gain"] == 0
    assert oracle["all"]["declared_verified"] == 3
    assert [label(i, j) for i in (0, 1) for j in (0, 1)] == [
        "neither",
        "gain",
        "loss",
        "both",
    ]


def test_fail_closed_when_scores_disagree():
    g, c, e = example(1, 1, 1, 1)
    e["results"]["joint_predicted"]["joint"] = 0
    with pytest.raises(ValueError, match="Inconsistent gates"):
        inspect(g, c, e)
    c["claims"]["predicted"]["complete"] = 0
    with pytest.raises(ValueError, match="Raw agreement"):
        inspect(g, c, e)
