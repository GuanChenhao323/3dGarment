import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "method", "rule", "arm", "policy", "metric", "source")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_reuse():
    d = {(r["group"], r["method"], r["rule"]): r for r in read("relative_drift_scores")}
    assert len(d) == 27
    old = {
        (r["group"], r["policy"]): r
        for r in read("height_drawing_scores")
        if r["arm"] == "height"
    }
    attempts = {
        (r["group"], r["method"], r["rule"]): r for r in read("relative_drift_trials")
    }
    assert len(attempts) == 18
    for (g, m, k), r in d.items():
        z = old[g, k]
        assert 0 <= r["joint"] <= min(r["self_pass"], r["verified"], r["full_rule"])
        assert (
            r["peak_um"] <= (10000 if m == "archive" else 30000)
            and r["t1_fail"] <= z["t1_fail"]
        )
        assert z["full_rule"] == r["full_rule"] and z["complete"] == r["complete"]
        assert r["over"] == old[g, "raw"]["over"] - r["fixed"] + r["harmed"]
        if m == "archive":
            assert all(v == z[j] for j, v in r.items() if j in z)
            continue
        a = attempts[g, m, k]
        assert a["satisfied"] == z["self_pass"]
        assert a["proposal_peak_um"] <= 30000
        assert a["accepted"] + a["satisfied"] == r["self_pass"]
        assert r["n"] == a["tried"] + a["satisfied"] + a["missing"] + a["failed"]
        assert a["tried"] == sum(
            a[j]
            for j in (
                "accepted",
                "residual",
                "infeasible",
                "numerical",
                "cut",
                "degenerate",
            )
        )
        assert a["tried"] == attempts[g, "move", k]["tried"]
        assert z["joint"] <= r["joint"] <= z["joint"] + a["accepted"]


def test_effects():
    d = {(r["group"], r["method"], r["rule"]): r for r in read("relative_drift_scores")}
    pairs = read("relative_drift_pairs")
    assert len(pairs) == 144
    for r in pairs:
        g, m, k = r["group"], r["method"], r["rule"]
        a, b = d[g, r["source"], "predicted"], d[g, m, k]
        metric = r["metric"]
        assert r["higher"] + r["lower"] <= a["n"] and r["lo"] <= r["hi"]
        if metric.endswith("_ppm"):
            key = metric[:-3] + "sum"
            assert abs((a[key] - b[key]) / a["n"] - r["delta"]) <= 0.501
        else:
            assert r["higher"] - r["lower"] == a[metric] - b[metric]
            assert r["delta"] == round(1e6 * (a[metric] - b[metric]) / a["n"])
    x, y, z = (d["all", m, "predicted"] for m in ("relative", "move", "archive"))
    mode = d["all", "relative", "mode"]
    flags = {
        "joint": int(x["joint"] >= max(y["joint"], mode["joint"]) + 5),
        "verified": int(
            x["verified"] >= max(z["verified"], y["verified"], mode["verified"])
        ),
        "cuts": int(x["t1_fail"] <= z["t1_fail"]),
        "fidelity": int(all(z[k] - x[k] <= 1000000 for k in ("iou_sum", "f1_sum"))),
    }
    assert read("relative_drift_gate") == [
        {**flags, "advance": int(all(flags.values()))}
    ]


def test_common_geometry():
    rows = read("relative_drift_common")
    assert len(rows) == 18
    by = {(r["group"], r["rule"], r["method"]): r for r in rows}
    assert len(by) == 18
    for (g, k, m), v in by.items():
        if m == "move":
            a, b = v, by[g, k, "relative"]
            assert a["n"] == b["n"]
            assert a["total_um_sum"] <= b["total_um_sum"] + a["n"]
            for row in (a, b):
                assert row["peak_um_max"] <= 30000
                assert row["total_um_sum"] >= row["peak_um_sum"]
                for j in ("total_um", "peak_um", "drift_ppm"):
                    assert (
                        row[j + "_max"] <= row[j + "_sum"] <= row[j + "_max"] * row["n"]
                    )


def test_t2_sources():
    import csv
    from pathlib import Path

    with (
        Path(__file__).resolve().parents[1] / "reports/relative_drift_sources.csv"
    ).open(encoding="ascii") as f:
        rows = [
            {k: v if k in ("method", "winner") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    assert len(rows) == 12
    scores = {
        (r["method"], r["rule"]): r
        for r in read("relative_drift_scores")
        if r["group"] == "all"
    }
    for row in rows:
        assert (
            sum(row[k] for k in ("matched_only", "default_only", "both", "other"))
            == row["n"]
        )
        assert row["joint"] <= row["verified"] <= row["n"] * row["complete"]
        assert row["matched"] >= row["matched_only"] + row["both"]
        assert row["unmatched"] >= row["default"] >= row["default_only"] + row["both"]
        if row["complete"]:
            assert row["target_missing"] == row["unmatched"] == 0
    for m in ("relative", "move", "archive"):
        a, b = scores[m, "predicted"], scores[m, "equal"]
        for complete in (1, 0):
            paired = [x for x in rows if x["method"] == m and x["complete"] == complete]
            assert sorted(x["winner"] for x in paired) == ["equal", "predicted"]
            avg = a["strict"] - b["strict"]
            assert sum(
                x["n"] * (1 if x["winner"] == "predicted" else -1) for x in paired
            ) == (avg if complete else a["t2"] - b["t2"] - avg)
