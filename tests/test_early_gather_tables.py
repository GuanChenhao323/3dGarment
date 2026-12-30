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


def test_interventions():
    t = {(r["group"], r["arm"]): r for r in records("early_gather_scores")}
    assert len(t) == 30
    flows = {r["group"]: r for r in records("early_gather_flow")}
    assert len(flows) == 5
    timed = {
        r["group"]: r
        for r in records("joint_timing_scores")
        if r["arm"] == "aa" and r["stage"] == "final"
    }
    free = {(r["group"], r["arm"]): r for r in records("gather_menu_scores")}
    for group, n in (
        ("all", 500),
        ("changed", 23),
        ("miss", 18),
        ("unseen", 111),
        ("novel", 42),
    ):
        v = flows[group]
        seq = [
            v[k]
            for k in (
                "n",
                "signed",
                "kind",
                "donor",
                "amount",
                "transfer",
                "instruction",
                "execution",
                "cut",
                "joint",
            )
        ]
        assert seq == sorted(seq, reverse=True)
        assert seq[-1] + v["outside_signed"] == t[group, "aa"]["joint"]
        for arm in ("aa", "ac", "ca", "cc", "fa", "fc"):
            r = t[group, arm]
            assert (
                r["n"]
                == n
                == r["valid"]
                + r["generation_rejected"]
                + r["relation_rejected"]
                + r["solver_failed"]
            )
            assert r["joint"] <= min(r["verified"], r["full_rule"], r["self_pass"])
            assert r["fixed"] <= min(r["self_pass"], n - r["t1_fail"])
            if arm in ("fa", "fc"):
                if group == "miss":
                    # S365's miss row is 78 grid misses. Here it is the 18
                    # failed FC projections among 23 changed designs.
                    assert free[group, "center"]["n"] == 78
                    assert (
                        n
                        == free["changed", "center"]["n"]
                        - free["changed", "center"]["joint"]
                    )
                    assert r["complete"] == n and r["joint"] == 0
                    assert r["full_rule"] == (n if arm == "fc" else 0)
                    continue
                p = free[group, "aligned" if arm == "fa" else "center"]
            elif arm == "aa" and group in timed:
                p = timed[group]
            else:
                continue
            for k in (
                "complete",
                "full_rule",
                "self_pass",
                "joint",
                "t1_fail",
                "verified",
                "t2",
            ):
                assert p[k] == r[k]
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                assert round(r[k] / n) == p[k]
    diffs = records("early_gather_pairs")
    assert len(diffs) == 240
    for d in diffs:
        g, k, c, f = [d[x] for x in ("group", "arm", "control", "metric")]
        assert t[g, k][f] - t[g, c][f] == d["higher"] - d["lower"]
        # The Coupled versus Free comparison changes the head on all 500.
        cap = t[g, k]["n"]
        if (k, c) != ("cc", "fc"):
            cap = 0 if g in ("unseen", "novel") else min(cap, 23)
        assert d["higher"] + d["lower"] <= cap
    a, b = t["changed", "cc"], t["changed", "ac"]
    gate = {
        "joint": int(a["joint"] >= b["joint"] + 5),
        "fixed": int(a["fixed"] >= b["fixed"] + 5),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
    }
    assert records("early_gather_gate") == [
        {**gate, "advance": int(all(gate.values()))}
    ]
