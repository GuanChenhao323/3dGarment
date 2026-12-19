import pytest
from continued_role_tables import KEYS
from grade_continued_roles import combine
from symmetric_tables import MAIN, METRICS

from tests.test_plan_evidence_tables import read


def test_join_controls():
    s = {
        "unseen": True,
        "input": [1, 2, 3, 4],
        "scores": {
            "G_direct": {"verified": 0},
            **{k + "_" + MAIN: {"generation_rejected": 0} for k in "EPG"},
        },
    }
    r = {"input": [1, 2, 3, 8], "direct": {"verified": 0}, "reuse": "same"}
    out = combine(s, r)
    assert out["scores"]["C"] == out["scores"]["G"]
    with pytest.raises(ValueError, match="control"):
        combine(s, {**r, "input": [1, 2, 8, 4]})
    with pytest.raises(ValueError, match="control"):
        combine(s, {**r, "direct": {"verified": 1}})
    with pytest.raises(ValueError, match="reuse"):
        combine(s, {**r, "reuse": "rejected"})


def test_aggregate_reuse():
    index = {(r["group"], r["method"]): r for r in read("symmetric_scores")}
    rows = read("continued_roles_scores")
    scores = {(r["group"], r["method"]): r for r in rows}
    assert len(rows) == len(scores) == 8
    for group in ("all", "unseen"):
        for k in KEYS:
            a = scores[group, k]
            b = index[group, ("G" if k == "C" else k) + "_" + MAIN]
            assert a["joint"] <= min(a["own"], a["full_rule"], a["verified"])
            assert a["verified"] <= min(a["complete"], a["t2"])
            for f, v in a.items():
                if (k != "C" and f != "method") or f in (
                    "generation_rejected",
                    "complete",
                    "matched",
                    "n",
                ):
                    assert v == b[f]


def test_differences_and_interactions():
    scores = {
        x["method"]: x for x in read("continued_roles_scores") if x["group"] == "all"
    }
    pairs = read("continued_roles_effects")
    assert len(pairs) == 4 * len(METRICS)
    rows = {(x["metric"], x["contrast"]): x for x in pairs}
    for m in METRICS:

        def delta(a, b, metric=m):
            return scores[a][metric] - scores[b][metric]

        for tag in ("C-G", "E-P", "C-E", "interaction"):
            z = rows[m, tag]
            net = (
                delta("C", "G") - delta("E", "P")
                if tag == "interaction"
                else delta(*tag.split("-"))
            )
            assert z["higher"] + z["lower"] <= 500
            if not m.endswith("_ppm"):
                if tag != "interaction":
                    assert z["higher"] - z["lower"] == net
                net *= 1000000
            assert abs(z["ppm"] - net / 500) <= 0.500001
            assert z["lo"] <= z["ppm"] <= z["hi"]
    paths = read("continued_roles_paths")
    for tag in ("C-G", "E-P"):
        group = [z for z in paths if z["method"] == tag[0]]
        assert len(group) == 9 and sum(z["n"] for z in group) == 500
        assert all(z["joint_gain"] + z["joint_loss"] <= z["n"] for z in group)
        for f, d in (("joint_gain", "higher"), ("joint_loss", "lower")):
            assert sum(z[f] for z in group) == rows["joint", tag][d]
        for f, m in (("verified_change", "verified"), ("rule_change", "full_rule")):
            for v, d in ((1, "higher"), (-1, "lower")):
                assert sum(z["n"] for z in group if z[f] == v) == rows[m, tag][d]


def test_plot():
    from xml.etree import ElementTree

    from plot_symmetric_roles import ROOT, figure

    s = figure()
    assert s == (ROOT / "paper/symmetric_roles.svg").read_text(encoding="utf8")
    assert len(ElementTree.fromstring(s).findall(".//{*}circle")) == 8
