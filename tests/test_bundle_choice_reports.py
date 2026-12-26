"""Independent arithmetic and coverage checks on the bundle selection experiment."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "reference",
                    "group",
                    "metric",
                    "arm",
                    "control",
                    "bank",
                    "family",
                    "mode",
                    "policy",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_reference():
    scores = read("bundle_choice_scores")
    assert len(scores) == len({(r["group"], r["arm"]) for r in scores}) == 18
    prev = {r["group"]: r for r in read("height_scores") if r["arm"] == "height"}
    for r in scores:
        a = prev[r["group"]]
        for k in ("target", "pred", "match", "complete", "n"):
            assert r[k] == a[k]
        assert r["full_rule"] <= r["complete"] <= r["n"]
        assert r["other_hits"] <= r["three"] <= r["side"] <= r["kind"] <= r["match"]
        assert r["roles"] <= r["changed"] <= r["pred"]
        assert r["changed_design"] <= min(r["changed"], r["n"])
        if r["arm"] in ("height", "mode"):
            prefix = "" if r["arm"] == "height" else "mode_"
            assert (r["full_rule"], r["three"]) == (
                a[prefix + "named"],
                a[prefix + "hits"],
            )
        if r["arm"] in ("height", "fixed"):
            assert not r["roles"]


def test_rules():
    d = {(r["group"], r["arm"]): r for r in read("bundle_choice_scores")}
    eff = read("bundle_choice_pairs")
    assert len(eff) == len({(r["group"], r["control"], r["metric"]) for r in eff}) == 60
    for r in eff:
        g, m = r["group"], r["metric"]
        a, b = d[g, "joint"], d[g, r["control"]]
        assert r["positive"] + r["negative"] <= a["n"]
        assert r["lo_ppm"] <= r["hi_ppm"]
        assert r["delta_ppm"] == round((a[m] - b[m]) * 1e6 / a["n"])
        if m == "full_rule":
            assert a[m] - b[m] == r["positive"] - r["negative"]
    a, b = d["all", "joint"], d["all", "height"]
    flags = {
        "gain": int(a["full_rule"] - b["full_rule"] >= 5),
        "controls": int(
            a["full_rule"]
            > max(d["all", x]["full_rule"] for x in ("mode", "prior", "fixed"))
        ),
        "image": int(a["three"] > d["all", "shift"]["three"]),
        "preserve": int(a["side"] >= b["side"] and a["kind"] >= b["kind"]),
    }
    assert read("bundle_choice_gate") == [
        {**flags, "advance": int(all(flags.values()))}
    ]


def test_reference_type_accounting():
    cells = read("bundle_choice_types")
    assert (
        len(cells) == len({(r["group"], r["reference"], r["arm"]) for r in cells}) == 36
    )
    for r in read("bundle_choice_scores"):
        if r["arm"] not in ("joint", "height", "fixed"):
            continue
        s = [x for x in cells if x["group"] == r["group"] and x["arm"] == r["arm"]]
        for x in s:
            k = x["reference"]
            h = next(
                q
                for q in cells
                if q["reference"] == k
                and q["arm"] == "height"
                and q["group"] == r["group"]
            )
            assert x["three"] == h["three"] + x["gain"] - x["loss"]
            assert x["kind"] == x["gather" if k in ("minimum", "larger") else k]
            assert x["match"] == sum(x[p] for p in ("seam_equal", "ease", "gather"))
            if k == "larger":
                assert (x["match"], x["three"]) == (r["other_match"], r["other_hits"])
        for m in ("match", "kind", "side", "three"):
            assert sum(x[m] for x in s) == r[m]
