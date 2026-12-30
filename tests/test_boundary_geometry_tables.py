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


def test_boundary_execution():
    rows = records("boundary_geometry_scores")
    scores = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(scores) == 36
    for v in records("count_transfer_scores"):
        if v["arm"] == "type":
            continue
        z = scores[v["group"], "height_" + v["arm"]]
        assert all(
            x == z[k]
            for k, x in v.items()
            if k != "arm" and not (v["arm"] == "raw" and k in ("oriented", "unmapped"))
        )
        if v["arm"] == "raw":
            assert all(
                z[k] == scores[v["group"], "height_aligned"][k]
                for k in ("oriented", "unmapped")
            )
    changes = records("boundary_geometry_changes")
    assert len(changes) == len({(v["group"], v["exact_state"]) for v in changes}) == 12
    for v in records("boundary_energy_scores"):
        if v["arm"] not in ("height", "joint") or v["group"] not in (
            "all",
            "unseen",
            "novel",
        ):
            continue
        rows = [r for r in changes if r["group"] == v["group"]]
        assert sum(r["n"] for r in rows) == v["n"]
        assert (
            sum(
                r["n"]
                for r in rows
                if r["exact_state"]
                in ("both", "gain" if v["arm"] == "joint" else "loss")
            )
            == v["exact"]
        )
        assert v["oriented"] == scores[v["group"], v["arm"] + "_aligned"]["oriented"]
    for (g, k), v in scores.items():
        assert (
            sum(
                v[m]
                for m in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "valid",
                )
            )
            == v["n"]
        )
        assert v["verified"] <= v["strict"] <= v["t2"] <= v["valid"]
        assert v["joint"] <= min(v["verified"], v["full_rule"], v["self_pass"])
        assert v["peak_um"] <= (0 if k.endswith("_raw") else 10000)
    pairs = records("boundary_geometry_pairs")
    assert (
        len(pairs)
        == len({(v["group"], v["arm"], v["control"], v["metric"]) for v in pairs})
        == 378
    )
    for r in pairs:
        a, b = (scores[r["group"], r[k]] for k in ("arm", "control"))
        m = r["metric"]
        if m.endswith("_ppm"):
            d = a[m[:-4] + "_sum"] - b[m[:-4] + "_sum"]
            assert abs(r["delta"] - d / a["n"]) <= 0.51
        elif m != "cd_um":
            d = a[m] - b[m]
            assert abs(r["delta"] - d * 1e6 / a["n"]) <= 0.51
            assert d == r["higher"] - r["lower"]
        if (r["arm"], r["control"]) == (
            "joint_aligned",
            "height_aligned",
        ) and m + "_gain" in changes[0]:
            sub = [v for v in changes if v["group"] == r["group"]]
            assert sum(v[m + "_gain"] for v in sub) == r["higher"]
            assert sum(v[m + "_loss"] for v in sub) == r["lower"]
    (primary,) = [
        r
        for r in pairs
        if (r["group"], r["arm"], r["control"], r["metric"])
        == ("all", "joint_aligned", "height_aligned", "joint")
    ]
    a, b = (scores["all", k + "_aligned"] for k in ("joint", "height"))
    (gate,) = records("boundary_geometry_gate")
    assert gate["paired"] == int(primary["lo"] > 0)
    assert gate["valid"] == int(all(a[m] >= b[m] for m in ("t2", "verified", "valid")))
    assert gate["cuts"] == int(a["t1_fail"] <= b["t1_fail"])
    assert gate["shape"] == int(
        all(a[m] >= b[m] - a["n"] * 2000 for m in ("iou_sum", "f1_sum"))
    )
    assert gate["controls"] == int(
        a["joint"]
        >= max(scores["all", "joint_" + k]["joint"] for k in ("mode", "predicted"))
    )
    assert gate["advance"] == int(all(z for m, z in gate.items() if m != "advance"))
