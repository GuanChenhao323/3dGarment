import csv
from pathlib import Path


def read(name):
    path = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


SIZES = {"all": 500, "prior": 388, "unseen": 111, "new_order": 62, "new_graph": 34}


def check_totals(tag, archive):
    rows = {(r["support"], r["method"]): r for r in read(tag + "_scores")}
    original = {(r["support"], r["method"]): r for r in read(archive + "_scores")}
    for (s, k), r in rows.items():
        assert r["n"] == SIZES[s]
        a = original[s, k]
        assert all(r[f] == a[f] for f in r.keys() & a.keys())
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified_rule"]
            <= r["full_rule"]
            <= r["full_side"]
            <= r["full_kind"]
            <= r["complete"]
        )
        assert r["joint"] <= r["self_pass"]
        assert (
            sum(
                r[f]
                for f in ("bad_kind", "bad_side", "bad_amount", "bad_self", "joint")
            )
            == r["verified"]
        )
        assert (
            r["other_hits"]
            <= r["gather_hits"]
            <= r["hits"]
            <= r["matched"]
            <= r["seams"]
        )
    pairs = read(tag + "_pairs")
    for p in pairs:
        a, b = [rows[p["support"], p[k]] for k in ("method", "control")]
        n = p["n"]
        assert n == p["higher"] + p["lower"] + p["same"] == a["n"] == b["n"]
        k = p["metric"]
        diff = a[k] - b[k]
        assert round(diff * 1e6 / n) == p["delta_ppm"]
        if k not in ("other_hits", "gather_hits", "fixed_hits", "fixed_other"):
            assert diff == p["higher"] - p["lower"]
    return rows


def test_transfer():
    for name, old, count in (
        ("links", "conditional_garments", 2),
        ("degrees", "degree_garments", 3),
    ):
        tag = "intent_" + name
        scores = check_totals(tag, old)
        assert len(scores) == 15 and len(read(tag + "_pairs")) == count * 5 * 9
        rows = read(tag + "_transitions")
        assert len(rows) == count * 5 * 4
        for s, a, b in {(r["support"], r["method"], r["control"]) for r in rows}:
            part = {
                r["metric"]: r
                for r in rows
                if (r["support"], r["method"], r["control"]) == (s, a, b)
            }
            assert len(part) == 4 and sum(v["n"] for v in part.values()) == SIZES[s]
            for k, direction in ((a, "gain"), (b, "loss")):
                assert (
                    part[direction]["n"] + part["both"]["n"]
                    == scores[s, k]["incidence"]
                )
                for f in ("complete", "verified", "exact", "joint"):
                    assert (
                        sum(
                            v[f + "_" + direction] + v[f + "_both"]
                            for v in part.values()
                        )
                        == scores[s, k][f]
                    )
                    for v in part.values():
                        assert sum(v[f + "_" + col] for col in part) == v["n"]


def test_preserved_reference_totals():
    scores = check_totals("intent_rules", "conditional_controls")
    assert len(scores) == 20 and len(read("intent_rules_pairs")) == 120
    for s in SIZES:
        r = scores[s, "separate"]
        assert (
            r["hits"] == r["fixed_hits"]
            and r["full_rule"] == r["fixed_full"]
            and r["other_hits"] == r["fixed_other"]
        )
        for arm in ("equal", "measured", "coupled"):
            x = scores[s, arm]
            for k in (
                "n",
                "seams",
                "gathers",
                "other",
                "incidence",
                "exact",
                "oriented",
            ):
                assert r[k] == x[k]


def test_assignment_accounting():
    rows = read("gap_first_scores")
    assert len(rows) == 25
    ref = {(r["support"], r["method"]): r for r in read("intent_degrees_scores")}
    gain = {
        (r["support"], r["control"]): r
        for r in read("intent_degrees_transitions")
        if r["method"] == "degree" and r["metric"] == "gain"
    }
    for r in rows:
        s, k = r["support"], r["method"]
        lost = r["n"] - r["wrong"] - r["complete"]
        assert lost == r["panel"] + r["edge"] + r["tied"] + r["limited"]
        assert r["limited"] == 0
        assert 0 <= r["tied"] <= r["close"] <= lost
        assert max(r["above_panel"], r["above_edge"]) <= lost - r["close"]
        assert r["exact_tied"] <= r["exact_miss"] <= lost
        if r["control"] == "none":
            b = ref[s, k]
            assert (
                r["n"] == b["n"]
                and r["wrong"] == r["n"] - b["incidence"]
                and r["complete"] == b["complete"]
            )
        else:
            b = gain[s, r["control"]]
            assert (
                r["n"] == b["n"]
                and r["wrong"] == 0
                and r["complete"] == b["complete_gain"] + b["complete_both"]
            )


def test_conditions_and_clusters():
    conditions = read("plan_strata")
    clusters = read("plan_clusters")
    assert len(conditions) == 50 and len(clusters) == 20
    for z in clusters:
        a, b, k = [z[f] for f in ("method", "control", "metric")]
        rows = [
            r
            for r in conditions
            if (r["method"], r["control"], r["metric"]) == (a, b, k)
        ]
        assert len(rows) == 5 and sum(r["n"] for r in rows) == z["n"] == 500
        assert len({r["split"] for r in rows}) == 5
        for r in rows:
            assert r["first"] - r["second"] == r["higher"] - r["lower"]
            assert 0 <= r["higher"] + r["lower"] <= r["n"]
        d = sum(r["first"] - r["second"] for r in rows)
        assert z["leave_min"] == d - z["max_gain"]
        assert z["leave_max"] == d - z["min_gain"]
        assert z["groups"] == {"exact": 325, "runs": 267}[z["split"]]
        src = (
            "intent_rules" if k in ("joint", "exact_joint") else "conditional_controls"
        )
        totals = {
            r["method"]: r[k] for r in read(src + "_scores") if r["support"] == "all"
        }
        assert z["delta_ppm"] == d * 2000 == (totals[a] - totals[b]) * 2000
