from itertools import product

import pytest

from experiments.structure import choose_placement as chooser
from experiments.structure import cross_placement_choice as cross
from experiments.structure.plot_placement_choice import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_switch_cannot_lose_an_already_executed_program():
    for a, b in product((False, True), repeat=2):
        switch = chooser.choose({"satisfied": a}, {"clean": b})
        assert bool(switch) == (not a and b)
        if a:
            assert switch == 0


def test_mismatched_requests_refused():
    g = {"status": "ok", "geometry": {"panels": [], "stitches": []}}
    with pytest.raises(ValueError, match="Only coordinates"):
        chooser.choices(
            {"drawing": g, "rules": {"program": [1]}},
            {"drawing": g, "rules": {"program": [0]}},
        )


def test_crossed_scores():
    assert figure() == (ROOT / "paper/placement_choice.svg").read_text(encoding="utf8")
    s = {(r["support"], r["selector"], r["rule"]): r for r in read("placement_cross")}
    assert len(s) == 90
    assert [cross.decision(s)] == read("placement_cross_gate")
    assert (
        s["all", "shift", "program"]["direct"]
        == s["all", "program", "program"]["direct"]
    )
    for (t, m, k), z in s.items():
        a = s[t, m, "program"]
        assert all(a[w] == z[w] for w in ("matched", "complete", "direct", "different"))
        assert (
            z["joint"]
            <= z["verified"]
            <= z["strict"]
            <= z["complete"]
            <= z["valid"]
            <= z["n"]
        )
        assert z["joint"] <= min(z["self_pass"], z["full_rule"])
    for r in read("placement_scores"):
        if r["method"] == "select":
            x = s[r["support"], r["rule"], r["rule"]]
            assert x["direct"] == r["switched"]
            assert all(r[f] == x[f] for f in cross.grade.grade.FIELDS)
    pairs = read("placement_cross_pairs")
    assert len(pairs) == 660
    for p in pairs:
        t, k = p["support"], p["metric"]
        a = s[t, p["selector"], p["rule"]]
        b = s[t, p["baseline"], p["other_rule"]]
        if p["rule"] == p["other_rule"]:
            assert p["rise"] + p["fall"] <= b["different"]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - p["delta_ppm"]) <= 1
        else:
            assert a[k] - b[k] == p["rise"] - p["fall"]
            assert round(1e6 * (a[k] - b[k]) / a["n"]) == p["delta_ppm"]


def test_disagreements_have_positive_assignment_cost():
    c = {(r["support"], r["method"]): r for r in read("placement_costs")}
    pairs = read("placement_conflicts")
    assert len(c) == 4 and len(pairs) == 2
    for r in pairs:
        t = r["support"]
        both = r["smaller"] + r["larger"] + r["tied"]
        assert r["n"] == both + r["both_zero"] + r["removed"] + r["new"] + r["rejected"]
        assert c[t, "free"]["positive"] == both + r["removed"]
        assert c[t, "direct"]["positive"] == both + r["new"]
        for head in ("free", "direct"):
            x = c[t, head]
            assert x["initial"] <= x["complete"] <= x["valid"] <= x["n"]
            assert 0 < x["median_um"] <= x["max_um"]
            assert x["replay"] == x["valid"]
