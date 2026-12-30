import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_conditioned_recovery():
    scores = records("conditioned_count_scores")
    t = {(r["group"], r["arm"], r["stage"]): r for r in scores}
    assert len(scores) == len(t) == 36
    controls = {"coupled_image": "hh", "coupled_mode": "mode", "coupled_equal": "equal"}
    old = [r for r in records("corner_scores") if r["arm"] in controls]
    assert len(old) == 18
    for r in old:
        z = t[r["group"], controls[r["arm"]], r["stage"]]
        assert all(v == z[k] for k, v in r.items() if k != "arm")
    for (g, k, s), v in t.items():
        assert (
            sum(
                v[m]
                for m in (
                    "valid",
                    "relation_rejected",
                    "solver_failed",
                    "generation_rejected",
                )
            )
            == v["n"]
        )
        assert v["joint"] <= v["verified"] <= v["strict"] <= v["t2"] <= v["valid"]
        assert v["joint"] <= min(v["full_rule"], v["self_pass"])
        assert v["peak_um"] <= (10000 if s == "final" else 0)
        if k in ("hh", "ha", "ah", "aa"):
            assert t[g, k, "raw"]["full_rule"] == t[g, k, "final"]["full_rule"]
            base = t[g, k[0] + "h", "raw"]
            assert all(
                base[m] == t[g, k, "raw"][m]
                for m in (
                    "valid",
                    "matched",
                    "complete",
                    "f1_ppm_sum",
                    "iou_ppm_sum",
                    "t1_fail",
                    "over",
                    "cd_um_sum",
                )
            )
    pairs = records("conditioned_count_pairs")
    assert (
        len(pairs)
        == len({(v["group"], v["arm"], v["control"], v["metric"]) for v in pairs})
        == 198
    )
    maps = records("conditioned_count_maps")
    assert len(maps) == len({(v["group"], v["same_map"]) for v in maps}) == 6
    for r in pairs:
        a, b = (t[r["group"], r[k], "final"] for k in ("arm", "control"))
        m = r["metric"]
        if m in ("iou_ppm", "f1_ppm", "cd_um"):
            scale = 1 if m.endswith("_ppm") else 1000000
            delta = scale * (a[m + "_sum"] - b[m + "_sum"]) / a["n"]
        else:
            assert a[m] - b[m] == r["higher"] - r["lower"]
            delta = 1000000 * (a[m] - b[m]) / a["n"]
        assert abs(r["delta"] - delta) < 0.51
        if (r["arm"], r["control"]) == ("aa", "ha"):
            part = [v for v in maps if v["group"] == r["group"]]
            assert sum(v["n"] for v in part) == a["n"]
            assert all(
                v["redrawn"] <= v["instructions_changed"] <= v["n"] for v in part
            )
            if m + "_gain" in part[0]:
                assert sum(v[m + "_gain"] for v in part) == r["higher"]
                assert sum(v[m + "_loss"] for v in part) == r["lower"]
    (primary,) = [
        v
        for v in pairs
        if (v["group"], v["arm"], v["control"], v["metric"])
        == ("all", "aa", "ha", "joint")
    ]
    (gate,) = records("conditioned_count_gate")
    assert gate["paired"] == int(primary["lo"] > 0)
    assert gate["advance"] == int(all(v for k, v in gate.items() if k != "advance"))
