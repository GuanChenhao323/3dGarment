"""Check the image-only size transfer gate and public denominators without torch."""

import csv
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def counts():
    table = {(r["group"], r["arm"]): r for r in rows("seam_size_counts")}
    assert len(table) == len(rows("seam_size_counts")) == 16
    return table


def test_population_and_controls():
    q = counts()
    prev = {
        r["group"]: r for r in rows("pair_magnitude_counts") if r["arm"] == "predicted"
    }
    metrics = (
        "n",
        "eligible",
        "rejected",
        "valid",
        "cut_ok",
        "length_ok",
        "located",
        "combined",
    )
    for g, r in prev.items():
        assert all(r[k] == q[g, "original"][k] for k in metrics)
        for arm in ("original", "raw", "side", "pair"):
            z = q[g, arm]
            assert z["n"] == r["n"] and z["eligible"] == r["eligible"]
            assert 0 <= int(z["rejected"]) == int(r["eligible"]) - int(z["valid"])
            assert all(
                0 <= int(z["combined"]) <= int(z[k]) <= int(z["valid"])
                for k in ("cut_ok", "length_ok", "located")
            )
            assert all(float(z[k + "_mm"]) >= 0 for k in ("goal", "drawn", "rms"))


def test_gate_from_public_counts():
    q = counts()
    a, b, c, p = [q["all", m] for m in ("original", "raw", "side", "pair")]
    test = {
        "combined": int(p["combined"]) > max(int(a["combined"]), int(b["combined"]))
        and int(p["combined"]) >= int(c["combined"]),
        "located": int(p["located"]) > max(int(r["located"]) for r in (a, b, c)),
        "cut": int(p["cut_ok"]) >= int(a["cut_ok"]),
        "error": float(p["goal_mm"]) < min(float(r["goal_mm"]) for r in (a, b, c)),
    }
    test["advance"] = all(test.values())
    assert rows("seam_size_gate") == [{k: str(int(v)) for k, v in test.items()}]


def test_effects():
    q = counts()
    seen = set()
    for r in rows("seam_size_pairs"):
        key = tuple(r[k] for k in ("group", "metric", "arm", "control"))
        assert key not in seen
        seen.add(key)
        g, k, a, b = key
        x, y = q[g, a], q[g, b]
        gain, loss = int(r["gain"]), int(r["loss"])
        assert int(x[k]) - int(y[k]) == gain - loss
        assert 0 <= gain <= int(x[k]) and 0 <= loss <= int(y[k])
        assert int(x[k]) + loss <= int(x["eligible"])
        assert int(r["delta_ppm"]) == round(1e6 * (gain - loss) / int(x["n"]))
        assert int(r["lo"]) <= int(r["hi"]) and int(r["cluster_lo"]) <= int(
            r["cluster_hi"]
        )
    assert len(seen) == 80


def test_successive_conditions():
    q = counts()
    flow = rows("seam_size_flow")
    assert len(flow) == len({r["group"] for r in flow}) == 4
    for r in flow:
        z = q[r["group"], "pair"]
        assert r["eligible"] == z["eligible"]
        nums = [
            int(r[k])
            for k in (
                "eligible",
                "better_goal",
                "better_drawn",
                "lower_rms",
                "located",
                "cut",
                "length",
                "gathers",
            )
        ]
        assert nums == sorted(nums, reverse=True)
        assert nums[-1] >= 0 and nums[-2] <= int(z["combined"])
        assert int(r["located"]) <= int(z["located"])


def test_command_partition():
    table = counts()
    flow = {r["group"]: r for r in rows("seam_size_flow")}
    groups = rows("seam_size_commands")
    assert len(groups) == len({(r["group"], r["subset"]) for r in groups}) == 12
    for r in groups:
        g, s = r["group"], r["subset"]
        assert int(r["length_fail"]) == sum(
            int(r[k])
            for k in ("wrong_site", "wrong_donor", "wrong_amount", "correct_but_failed")
        )
        success = int(r["incorrect_but_passed"]) + int(r["correct_and_passed"])
        assert success + int(r["length_fail"]) == int(r["n"])
        if s == "eligible":
            assert r["n"] == table[g, "pair"]["eligible"]
            assert success == int(table[g, "pair"]["length_ok"])
        elif s == "placed_cut":
            assert success == int(table[g, "pair"]["combined"])
        else:
            assert s == "improved_placed_cut"
            assert r["n"] == flow[g]["cut"] and success == int(flow[g]["length"])


def test_amount_strata():
    rows1 = rows("amount_stratum")
    t = {(r["group"], r["metric"], r["step"]): r for r in rows1}
    assert len(t) == len(rows1) == 32
    c = {(r["group"], r["arm"]): r for r in rows("pair_magnitude_counts")}
    p = {
        (r["group"], r["metric"]): r
        for r in rows("pair_magnitude_pairs")
        if r["arm"] == "direction" and r["control"] == "predicted"
    }
    for (g, f, s), a in t.items():
        assert int(a["after"]) - int(a["before"]) == int(a["gain"]) - int(a["loss"])
        assert 0 <= int(a["already_located"]) <= int(a["gain"])
        assert int(a["delta_ppm"]) == round(
            1e6 * (int(a["gain"]) - int(a["loss"])) / int(a["n"])
        )
        if s == "amount":
            b = t[g, f, "remaining"]
            assert a["after"] == b["before"]
            assert a["before"] == c[g, "predicted"][f]
            assert b["after"] == c[g, "direction"][f]
            if (g, f) in p:
                for k in ("gain", "loss"):
                    assert int(a[k]) + int(b[k]) == int(p[g, f][k])
