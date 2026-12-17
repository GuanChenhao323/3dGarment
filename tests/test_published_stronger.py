"""Cross-check independent evaluation and the post hoc partition from aggregate files."""

import csv
from pathlib import Path


def table(name, *keys):
    with (Path(__file__).resolve().parents[1] / "reports" / f"{name}.csv").open(
        encoding="ascii"
    ) as f:
        rows = list(csv.DictReader(f))
    t = {
        tuple(row[k] for k in keys): {
            k: int(v) for k, v in row.items() if k not in keys
        }
        for row in rows
    }
    assert len(t) == len(rows)
    return t


def test_remaining_and_selected():
    s = table("strong_scores", "support", "arm")
    old = table("covariance_scores", "support", "arm")
    assert len(s) == 15
    for (tag, k), row in s.items():
        assert (
            row["n"]
            == {
                "all": 500,
                "selected": 14,
                "remaining": 486,
                "unseen": 111,
                "novel": 42,
            }[tag]
        )
        if (tag, k) in old:
            assert row == old[tag, k]
        assert row["predicted"] == row["matched"] + row["unmatched"]
        assert row["target"] == row["matched"] + row["missing"]
        assert row["clean"] <= row["safe"] <= row["complete"] <= row["valid"]
        assert row["valid"] + row["rejected"] == row["n"]
        if tag == "all":
            for field, val in row.items():
                if field not in ("iou_ppm", "f1_ppm", "motion_um", "max_um"):
                    assert val == s["selected", k][field] + s["remaining", k][field]
    assert s["selected", "no_ease"]["clean"] == s["selected", "full"]["safe"] == 14
    assert s["selected", "full"]["clean"] == 0


def test_flows_and_effects():
    s = table("strong_scores", "support", "arm")
    a = table("strong_addresses", "support", "vs")
    e = table("strong_effects", "support", "vs", "metric")
    assert len(a) == 10 and len(e) == 24
    for (tag, k), f in a.items():
        old, new = s[tag, k], s[tag, "strong"]
        assert f["n"] == old["n"] == new["n"]
        assert (
            sum(f[key] for key in ("stable", "changed", "lost", "new", "absent"))
            == s[tag, "no_ease"]["predicted"]
        )
        assert f["stable"] == sum(
            f[key] for key in ("still_good", "still_bad", "corrected", "introduced")
        )
        for z, key, flag in ((old, "lost", "corrected"), (new, "new", "introduced")):
            assert z["matched"] == f["stable"] + f["changed"] + f[key]
            assert 0 <= z["over"] - f["still_bad"] - f[flag] <= f["changed"] + f[key]
        gain = sum(n for name, n in f.items() if name.startswith("gain_"))
        loss = sum(n for name, n in f.items() if name.startswith("loss_"))
        assert gain - loss == new["clean"] - old["clean"]
        if tag in ("all", "remaining"):
            assert e[tag, k, "clean"]["higher"] == gain
            assert e[tag, k, "clean"]["lower"] == loss
        if tag == "all":
            for field, val in f.items():
                assert val == a["selected", k][field] + a["remaining", k][field]
    for (tag, k, m), v in e.items():
        old, new = s[tag, k], s[tag, "strong"]
        if m.endswith("_ppm"):
            delta = new[m + "_sum"] - old[m + "_sum"]
        else:
            assert v["higher"] - v["lower"] == new[m] - old[m]
            delta = (new[m] - old[m]) * 1000000
        assert abs(v["delta_ppm"] - delta / v["n"]) <= 0.500001
        assert v["positive"] + v["negative"] <= v["groups"] <= v["n"]
        assert v["lo_ppm"] <= v["hi_ppm"] and v["group_lo_ppm"] <= v["group_hi_ppm"]


def test_gate():
    s = table("strong_scores", "support", "arm")
    old = table("covariance_scores", "support", "arm")
    a, b = s["all", "strong"], s["all", "no_ease"]
    t = table("strong_gate")[()]
    flags = {
        "safe": a["safe"] > b["safe"],
        "controls": a["safe"]
        >= max(old["all", k]["safe"] for k in ("isotropic", "diagonal")),
        "clean": a["clean"] >= b["clean"],
        "remaining_no_ease": s["remaining", "strong"]["clean"]
        >= s["remaining", "no_ease"]["clean"],
        "remaining_full": s["remaining", "strong"]["clean"]
        > s["remaining", "full"]["clean"],
    }
    for k in ("iou_ppm", "f1_ppm"):
        flags[k] = a[k + "_sum"] + 1000000 >= b[k + "_sum"]
    assert all(t[k] == x for k, x in flags.items())
    if s["unseen", "strong"]["safe"] > s["unseen", "no_ease"]["safe"]:
        assert t["unseen_gain"] == 1
    assert t["advance"] == int(all(flags.values()) and t["unseen_gain"])


def test_attribution_reproduces_observed_f1_and_telescopes():
    rows = table("strong_attribution", "support", "panels", "metric")
    assert len(rows) == 18
    scores = table("strong_scores", "support", "arm")
    for (tag, group, m), v in rows.items():
        assert v["delta"] == v["p1e1"] - v["p0e0"]
        assert v["twice_panel"] + v["twice_edge"] == 2 * v["delta"]
        if group == "same":
            assert v["p0e0"] == v["p1e0"] and v["p0e1"] == v["p1e1"]
            assert v["twice_panel"] == 0
        if group == "all":
            for k, n in v.items():
                assert n == rows[tag, "same", m][k] + rows[tag, "changed", m][k]
            assert v["n"] == scores[tag, "strong"]["n"]
            if m == "ppm":
                assert v["p0e0"] == scores[tag, "no_ease"]["f1_ppm_sum"]
                assert v["p1e1"] == scores[tag, "strong"]["f1_ppm_sum"]
            else:
                assert v["p0e0"] >= scores[tag, "no_ease"]["matched"]
                assert v["p1e1"] >= scores[tag, "strong"]["matched"]
