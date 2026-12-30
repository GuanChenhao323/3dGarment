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


def test_adapted_transfer():
    t = {(r["group"], r["arm"], r["stage"]): r for r in records("exposed_scores")}
    assert len(t) == 36
    for (g, k, s), r in t.items():
        assert (
            r["valid"]
            + sum(
                r[f]
                for f in ("generation_rejected", "solver_failed", "relation_rejected")
            )
            == r["n"]
        )
        assert r["joint"] <= min(r["verified"], r["self_pass"], r["full_rule"])
        assert r["verified"] <= r["strict"] <= min(r["complete"], r["t2"])
        assert r["complete"] == t[g, k, "raw"]["complete"]
        if g == "all":
            for m, v in r.items():
                if type(v) is int:
                    assert v == sum(
                        t[h, k, s][m] for h in ("sewn", "exact", "unsigned")
                    )
    for r in records("joint_timing_scores"):
        if r["arm"] == "aa" and r["group"] != "focus":
            cur = t[r["group"], "original", r["stage"]]
            for key, v in r.items():
                if type(v) is int and key not in ("iou_ppm", "f1_ppm", "cd_um"):
                    assert v == cur[key.removesuffix("_sum")]
    pairs = records("exposed_pairs")
    assert len(pairs) == 126
    for r in pairs:
        a, b = [t[r["group"], r[k], "final"][r["metric"]] for k in ("arm", "control")]
        assert r["gain"] - r["loss"] == a - b
    (gate,) = records("exposed_gate")
    assert gate["advance"] == int(all(v for k, v in gate.items() if k != "advance"))
    a, b, c = [t["all", k, "final"] for k in ("original", "teacher", "exposed")]
    assert gate["transfer"] == int(
        c["complete"] >= 5 + max(a["complete"], b["complete"])
    )
    assert gate["cut"] == int(c["t1_fail"] <= a["t1_fail"])
    assert gate["shape"] == int(
        all(c[m] >= a[m] - 2000 * a["n"] for m in ("iou_ppm", "f1_ppm"))
    )
    assert gate["joint"] == int(
        all(
            t[g, "exposed", "final"]["joint"] >= t[g, k, "final"]["joint"]
            for k in ("original", "teacher")
            for g in ("all", "unseen")
        )
    )
    assert gate["sewn"] == int(
        t["sewn", "exposed", "final"]["complete"]
        >= 3 + t["sewn", "teacher", "final"]["complete"]
    )
