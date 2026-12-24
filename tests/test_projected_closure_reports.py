"""Reconcile independent matching with the fixed 20 mm check."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def lookup(name):
    rows = read(name)
    out = {
        (v["group"], v["arm"]): {
            k: int(z) for k, z in v.items() if k not in ("group", "arm")
        }
        for v in rows
    }
    assert len(rows) == len(out) == 15
    return out


def test_paths():
    screen = {
        (r["group"], r["arm"]): int(r["after"])
        for r in read("projected_screen_counts")
        if r["mm"] == "20"
    }
    scores = lookup("projected_closure_scores")
    for k, t in lookup("projected_closure_transfer").items():
        z = scores[k]
        assert z["n"] == t["n"] == {"all": 500, "unseen": 111, "novel": 42}[k[0]]
        assert z["screen"] == screen[k] == z["n"] - t["outside"]
        assert (
            sum(
                t[f]
                for f in (
                    "unmatched",
                    "unverified",
                    "unsigned",
                    "command",
                    "self_fail",
                    "both",
                )
            )
            == z["screen"]
        )
        assert (
            t["both"] + t["joint_only"]
            == z["signed_joint"]
            <= z["signed_verified"]
            <= z["verified"]
            <= z["complete"]
        )
        assert t["joint_only"] <= t["outside"]
        assert z["signed_joint"] <= z["joint"] <= min(z["full_rule"], z["self_pass"])
        assert z["screen"] - t["unmatched"] <= z["complete"]


def test_paired_effects_and_gate():
    scores = lookup("projected_closure_scores")
    rows = read("projected_closure_pairs")
    assert (
        len(rows)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in rows})
        >= 90
    )
    for r in rows:
        a, b = [scores[r["group"], r[f]] for f in ("arm", "control")]
        m = r["metric"]
        h, l = int(r["gain"]), int(r["loss"])
        assert h + l <= a["n"] and 1 <= int(r["orders"]) <= a["n"]
        assert int(r["lo"]) <= int(r["hi"]) and int(r["cluster_lo"]) <= int(
            r["cluster_hi"]
        )
        diff = a[m] - b[m]
        if m.endswith("_ppm"):
            assert abs(diff - int(r["delta_ppm"])) <= 1
        else:
            assert diff == h - l and round(1e6 * diff / a["n"]) == int(r["delta_ppm"])
    a, b = [scores["all", t] for t in ("predicted", "equal")]
    ok = (
        a["signed_verified"] > b["signed_verified"]
        and a["signed_joint"] > b["signed_joint"]
        and a["t1_fail"] <= b["t1_fail"]
    )
    for m in ("iou_ppm", "f1_ppm"):
        assert a[m] - b[m] != -1000
        ok &= a[m] >= b[m] - 1000
    assert read("projected_closure_gate") == [{"benefit": str(int(ok))}]


def test_coverage_partition():
    z = lookup("projected_closure_scores")
    a, b = z["all", "predicted"], z["all", "equal"]
    t = {
        r["initial_match"]: {k: int(v) for k, v in r.items() if k != "initial_match"}
        for r in read("projected_match_effects")
    }
    assert sum(r["n"] for r in t.values()) == 500
    assert t["both"]["n"] + t["equal"]["n"] == b["complete"]
    assert t["both"]["n"] + t["predicted"]["n"] == a["complete"]
    for r in read("projected_closure_pairs"):
        k = r["metric"]
        if (
            r["group"] != "all"
            or r["arm"] != "predicted"
            or r["control"] != "equal"
            or k not in ("t2", "signed_joint", "signed_verified")
        ):
            continue
        total, gain, loss = [
            sum(s[k + "_" + name] for s in t.values())
            for name in ("both", "gain", "loss")
        ]
        assert (gain, loss) == (int(r["gain"]), int(r["loss"]))
        assert (total + gain, total + loss) == (a[k], b[k])


def test_figure_replays():
    from paper.plot_projected_match_effects import OUT, render

    assert OUT.read_text(encoding="utf-8") == render()
