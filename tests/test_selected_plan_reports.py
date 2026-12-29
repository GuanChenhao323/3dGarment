"""Check the selected-plan tables against both frozen controls and full training support."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v if k in ("arm", "group", "control", "metric", "policy") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def scores(name):
    return {(v["group"], v["arm"]): v for v in read(name)}


def test_height_and_order_controls():
    rows = scores("selected_scores")
    assert len(rows) == 15
    for table in ("height_scores", "composition_order"):
        for v in read(table):
            if v["arm"] == "height":
                row = rows[v["group"], "height"]
                assert all(v[k] == row[k] for k in v.keys() & row.keys())
    for v in rows.values():
        assert (
            v["full"]
            <= v["direction"]
            <= v["kind"]
            <= v["oriented"]
            <= v["incidence"]
            <= v["both"]
            <= v["valid"]
            <= v["n"]
        )
        assert v["named"] <= v["complete"] <= v["valid"]
        assert v["hits"] <= v["match"] <= min(v["target"], v["pred"])


def test_copied_and_restricted():
    cap = scores("selected_support")
    rows = scores("selected_scores")
    orig = {(v["group"], v["policy"]): v for v in read("parent_support")}
    alt = scores("selected_copies")
    assert len(cap) == len(alt) == 12
    for (g, m), v in cap.items():
        a = alt[g, m]
        z = rows[g, m]
        assert a["copy_named"] <= z["complete"]
        assert a["copy_full"] <= z["direction"]
        assert v["shared"] >= max(v["median"], v["copy"])
        assert v["shared"] <= v["role"] <= v["structure"] <= v["n"]
        assert z["valid"] <= a["used"] <= (2 if m == "prefix" else 4) * z["valid"]
        assert a["copy_full"] == z["full"] + a["gain"] - a["loss"]
        for k in ("structure", "role", "median", "copy", "shared"):
            ref = orig[g, k]
            assert v[k] <= ref["free"]
            if m == "prefix":
                assert v[k] <= min(ref["one"] + ref["two"], cap[g, "greedy"][k])


def test_paired_and_decision():
    t = scores("selected_scores")
    pairs = read("selected_pairs")
    assert len(pairs) == 108
    for row in pairs:
        g, c, k = row["group"], row["control"], row["metric"]
        a, b = t[g, "greedy"], t[g, c]
        assert row["gain"] - row["loss"] == a[k] - b[k]
        assert row["delta"] == round(1e6 * (a[k] - b[k]) / a["n"])
        assert row["lo"] <= row["hi"]
    x = t["novel", "greedy"]["oriented"]
    a, b = t["all", "greedy"], t["all", "height"]
    flags = {
        "novel": int(x >= t["novel", "height"]["oriented"] + 3),
        "others": int(x > max(t["novel", m]["oriented"] for m in ("prefix", "top"))),
        "all": int(b["oriented"] - a["oriented"] <= 5),
        "programs": int(b["full"] - a["full"] <= 2),
    }
    n = scores("selected_support")["novel", "greedy"]["shared"]
    assert read("selected_plan_gate") == [
        {**flags, "advance": int(all(flags.values())), "diagnose": int(n < 15)}
    ]


def test_depth_reproduces_sealed_choices():
    v = read("source_list_depth")
    assert len(v) == 24
    table = scores("selected_support")
    for g in ("novel", "supported"):
        for arm in ("greedy", "top"):
            part = [r for r in v if r["group"] == g and r["arm"] == arm]
            assert [t["k"] for t in part] == [2, 4, 8, 16, 32, 64]
            for row in part:
                assert row["n"] == sum(
                    row[k]
                    for k in ("no_panel", "no_links", "no_role", "no_scale", "shared")
                )
                assert (
                    0
                    <= row["shared"]
                    <= row["role"]
                    <= row["structure"]
                    <= row["panels"]
                    <= row["n"]
                )
            for key in ("panels", "structure", "role", "copy", "median", "shared"):
                seq = [r[key] for r in part]
                assert seq == sorted(seq)
                if key != "panels" and g == "novel":
                    assert seq[1] == table["novel", arm][key]
                    if arm == "greedy":
                        assert seq[0] == table["novel", "prefix"][key]
