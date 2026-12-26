"""Independent arithmetic and coverage checks on the geometry experiment."""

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
                    "group",
                    "metric",
                    "arm",
                    "control",
                    "policy",
                    "comparison",
                    "block",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def check_stages(r, expected):
    assert (
        r["n"]
        == expected["n"]
        == sum(
            r[x]
            for x in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
    )
    assert (
        r["oriented"]
        == expected["oriented"]
        == sum(r[x] for x in ("unmapped", "wrong", "downstream", "ordered_joint"))
    )
    assert (
        r["ordered_joint"] + r["off_order"]
        == r["joint"]
        <= min(r["verified"], r["full_rule"], r["self_pass"])
    )
    assert (
        r["exact_joint"] <= r["exact_verified"] <= min(r["verified"], expected["exact"])
    )
    assert r["verified"] <= r["strict"] <= r["t2"] <= r["valid"]
    assert 0 <= r["peak_um"] <= 10000
    if r["policy"] == "raw":
        assert r["peak_um"] == r["fixed"] == r["harmed"] == 0
    assert r["hits"] == r["ease_hits"] + r["plain_hits"] + r["gather_hits"]
    for k in ("iou", "f1"):
        assert r[k + "_ppm"] == round(r[k + "_sum"] / r["n"])


def check_effect(r, a, b):
    m = r["metric"]
    assert 0 <= r["higher"] + r["lower"] <= a["n"] == b["n"]
    if m.endswith("_ppm"):
        s = m[:-3] + "sum"
        assert abs(r["delta"] - (a[s] - b[s]) / a["n"]) <= 0.501
    else:
        assert a[m] - b[m] == r["higher"] - r["lower"]
        assert r["delta"] == round(1e6 * (a[m] - b[m]) / a["n"])
    assert 1 < r["groups"] <= a["n"] and r["lo"] <= r["hi"]


def test_stages_and_denominators():
    prior = {(r["group"], r["arm"]): r for r in read("height_scores")}
    scores = read("height_drawing_scores")
    assert (
        len(scores) == len({(r["group"], r["arm"], r["policy"]) for r in scores}) == 48
    )
    for r in scores:
        check_stages(r, prior[r["group"], r["arm"]])


def test_differences():
    t = {(r["group"], r["arm"], r["policy"]): r for r in read("height_drawing_scores")}
    contrasts = read("height_drawing_pairs")
    assert (
        len(contrasts)
        == len({(r["group"], r["control"], r["metric"]) for r in contrasts})
        == 171
    )
    for r in contrasts:
        g, k = r["group"], r["control"]
        a = t[g, "height", "predicted"]
        b = t[g, "height", k] if k in ("mode", "equal", "raw") else t[g, k, "predicted"]
        check_effect(r, a, b)
    a, b, c = (
        t["all", "height", "predicted"],
        t["all", "mean", "predicted"],
        t["all", "height", "mode"],
    )
    (d,) = [
        v
        for v in contrasts
        if (v["group"], v["control"], v["metric"]) == ("all", "mean", "joint")
    ]
    flags = {
        "paired": int(d["lo"] > 0),
        "alternatives": int(
            a["joint"]
            > max(
                c["joint"],
                t["all", "reverse", "predicted"]["joint"],
                t["all", "regional", "predicted"]["joint"],
            )
        ),
        "verified": int(a["verified"] >= max(c["verified"], b["verified"])),
        "cuts": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(min(a[k] - b[k] for k in ("iou_sum", "f1_sum")) >= -1000000),
    }
    assert read("height_drawing_gate") == [
        {**flags, "promote": int(all(flags.values()))}
    ]


def test_split_by_layout_and_commands():
    rows = read("height_drawing_overlap")
    pairs = read("height_drawing_pairs")
    for k in ("mean", "regional", "reverse"):
        s = [r for r in rows if r["control"] == k]
        assert len(s) == 4 and sum(r["n"] for r in s) == 500
        for r in pairs:
            if (
                r["group"] != "all"
                or r["control"] != k
                or r["metric"]
                not in ("t2", "verified", "joint", "full_rule", "self_pass")
            ):
                continue
            for m, axis in (("gain", "higher"), ("loss", "lower")):
                assert sum(x[r["metric"] + "_" + m] for x in s) == r[axis]
                assert not any(
                    x[r["metric"] + "_" + m]
                    for x in s
                    if x["comparison"] == "identical"
                )


def test_reconcile_search():
    w = read("height_witness_check")
    s = read("height_drawing_scores")
    for g in ("all", "unseen", "novel"):
        block = [r for r in w if r["group"] == g]
        (a,) = [r for r in block if r["block"] == "all"]
        for k, c in a.items():
            if k in ("group", "block"):
                continue
            assert sum(r[k] for r in block if r["block"] != "all") == c
        for v, p in (("height", "predicted"), ("mode", "mode")):
            (t,) = [
                r for r in s if (r["group"], r["arm"], r["policy"]) == (g, "height", p)
            ]
            assert a[v + "_joint"] == t["joint"] and a[v] == t["full_rule"]
            assert a[v] == a["both"] + a[v + "_only"]
        assert a["joint_gain"] - a["joint_loss"] == a["height_joint"] - a["mode_joint"]
        for key in ("h_", "m_"):
            assert sum(c for k, c in a.items() if k.startswith(key)) == a["n"]
