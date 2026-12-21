from experiments.structure import grade_turning as turn
from tests.test_plan_evidence_tables import read


def test_obstructions():
    diag = {r["layout"]: r for r in read("contact_obstructions")}
    assert len(diag) == 2
    for name, r in diag.items():
        earlier = next(
            x
            for x in read("contact_failure_paths")
            if x["subset"] == "exact" and x["layout"] == name and x["method"] == "fixed"
        )
        assert r["n"] == 500 == r["outside"] + earlier["n"]
        assert (
            r["correspondence"]
            == earlier["n"] - earlier["complete"]
            == r["panel"] + r["role"] + r["edge"]
        )
        assert r["tolerance"] == earlier["aligned"] - earlier["t2_aligned"]
        assert r["later"] + r["passed"] == earlier["t2_aligned"]
        assert r["passed"] == earlier["joint"]
    v = read("contact_radius")
    assert len(v) == 6
    for r in v:
        assert (
            r["n"]
            == diag[r["layout"]]["tolerance"]
            == sum(r[k] for k in ("endpoint", "direction", "coupled", "feasible"))
        )
        assert r["endpoint"] <= r["seam_equal"] + r["ease"] + r["gather"]
        assert r["clean"] <= r["feasible"]


def scores(name):
    s = {(r["support"], r["method"], r["rule"]): r for r in read(name + "_scores")}
    for (_, _, rule), r in s.items():
        assert (
            sum(
                r[k]
                for k in (
                    "valid",
                    "solver_failed",
                    "generation_rejected",
                    "relation_rejected",
                )
            )
            == r["n"]
        )
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified"]
            <= r["strict"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["joint"] <= min(r["full_rule"], r["self_pass"])
        assert r["strict"] <= r["t2"] <= r["valid"]
        assert 0 <= r["peak_um"] <= (0 if rule == "raw" else 10000)
    pairs = read(name + "_pairs")
    for x in pairs:
        t, k = x["support"], x["metric"]
        a = s[t, x["method"], x["rule"]]
        b = s[t, x["baseline"], x["other_rule"]]
        assert x["rise"] + x["fall"] <= a["n"] == b["n"]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - x["delta_ppm"]) <= 1
        else:
            assert a[k] - b[k] == x["rise"] - x["fall"]
            assert round((a[k] - b[k]) * 1e6 / a["n"]) == x["delta_ppm"]
    for r in read("contact_drawings"):
        if r["layout"] != "coupled" or (name == "turning" and r["method"] == "raw"):
            continue
        m = "archive" if name == "turning" else "free"
        a = s[r["support"], m, r["method"]]
        for k in turn.grade.FIELDS:
            assert r[k] == a[k]
    return s, pairs


def test_turning():
    s, pairs = scores("turning")
    assert len(s) == 45 and len(pairs) == 440
    assert [turn.decision(s)] == read("turning_gate")
    actions = read("turning_steps")
    assert len(actions) == 30
    for x in actions:
        t, m, k = x["support"], x["method"], x["rule"]
        a, b = s[t, m, k], s[t, "archive", k]
        assert sum(x[f] for f in turn.STATES) == x["n"]
        assert a["self_pass"] == x["satisfied"] + x["accepted"]
        assert x["satisfied"] == b["self_pass"]
        for f in ("matched", "complete", "full_rule"):
            assert a[f] == b[f]
        assert a["joint"] >= b["joint"]
