import numpy as np

from experiments.structure import grade_regional_panels as g


def test_short_lists_and_missing_output():
    missing = g.summarize({"limit": 1}, [])
    assert missing["empty"] == missing["cap"] == missing["short"] == 1
    assert all(missing[k] == 0 for k in g.METRICS)
    z = {"graph": 1, "exact": 0, "direction": 0, "amount": 0}
    out = g.summarize({"limit": 0}, [z, {**z, "exact": 1}])
    assert out["first_exact"] == 0 and out["four_exact"] == out["first_graph"] == 1


def test_gate_keeps_subset_and_all_controls():
    def rows():
        return {
            m: {"first_exact": 200, "first_graph": 3, "first_amount": 75, "cap": 0}
            for m in g.ALL
        }

    n = rows()
    n["group"]["first_graph"] = 6
    u = {"n": 42, "first_graph": 9, "four_graph": 20}
    assert g.gate(rows(), n, u) == {"advance": 1, "complement": 0, "proposal_gap": 1}
    for k, x in (("first_exact", 194), ("first_amount", 74), ("cap", 1)):
        a = rows()
        a["group"][k] = x
        assert not g.gate(a, n, u)["advance"]
    n["random"]["first_graph"] = 6
    assert g.gate(rows(), n, {**u, "four_graph": 21}) == {
        "advance": 0,
        "complement": 1,
        "proposal_gap": 0,
    }


def test_calibration_loss_includes_null_classes():
    m = {k: {"p": np.diag([7.0, 4.0, 2.0])} for k in ("random", "group")}
    weights = g.src.fit.calibrate(m)
    record = {
        "weights": {k: {"p": v["p"].tolist()} for k, v in weights.items()},
        "gram": m,
        "sample": list(range(10)),
        "families": 4,
    }
    rows = {r["method"]: r for r in g.calibration(record)}
    assert rows["global"]["group_loss_ppm"] == 700000
    assert rows["group"]["group_loss_ppm"] < 700000
