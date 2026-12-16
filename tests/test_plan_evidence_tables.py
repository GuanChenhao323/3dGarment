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


def crosscheck(prefix):
    indexed = {(r["support"], r["method"]): r for r in read(prefix + "_scores")}
    for (tag, method), r in indexed.items():
        assert r["n"] == SIZES[tag]
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified_rule"]
            <= r["full_rule"]
            <= r["full_side"]
            <= r["full_kind"]
            <= r["complete"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["verified"] == sum(
            r[f] for f in ("bad_kind", "bad_side", "bad_amount", "bad_self", "joint")
        )
        assert (
            r["other_hits"]
            <= r["gather_hits"]
            <= r["hits"]
            <= r["matched"]
            <= r["seams"]
        )
        assert r["joint"] <= r["self_pass"] <= r["valid"]
    pairs = read(prefix + "_pairs")
    for p in pairs:
        a, b = [indexed[p["support"], p[k]] for k in ("method", "control")]
        f = p["metric"]
        assert p["higher"] + p["lower"] + p["same"] == p["n"] == a["n"] == b["n"]
        diff = a[f] - b[f]
        if f.endswith("_ppm"):
            assert abs(diff - p["delta_ppm"]) <= 1
        else:
            assert round(diff * 1e6 / p["n"]) == p["delta_ppm"]
            if f in (
                "verified",
                "joint",
                "complete",
                "exact_joint",
                "strict",
                "t2",
                "t1_fail",
                "full_rule",
            ):
                assert p["higher"] - p["lower"] == diff
    full = {
        (r["method"], r["control"], r["metric"]): r
        for r in pairs
        if r["support"] == "all" and not r["metric"].endswith("_ppm")
    }
    cluster = read(prefix + "_clusters")
    assert len(cluster) == len(full)
    for c in cluster:
        p = full.pop((c["method"], c["control"], c["metric"]))
        assert c["n"] == 500 and c["groups"] == 325 and c["largest"] == 23
        assert c["delta_ppm"] == p["delta_ppm"]
        assert (
            c["leave_min"] + c["max_gain"]
            == c["leave_max"] + c["min_gain"]
            == round(p["delta_ppm"] / 2000)
        )
    return indexed


def test_gather_controls():
    g = crosscheck("gather_attribution")
    assert len(g) == 20
    for file in ("conditional_controls_scores", "intent_rules_scores"):
        for r in read(file):
            if r["method"] in ("separate", "equal"):
                z = g[r["support"], r["method"]]
                assert all(z[k] == v for k, v in r.items())
    for tag in SIZES:
        for k in (
            "pinned",
            "nonmodal",
            "other",
            "gathers",
            "requests",
            "seams",
            "incidence",
            "exact",
        ):
            assert (
                len({g[tag, m][k] for m in ("fixed", "local", "equal", "separate")})
                == 1
            )
    rows = read("gather_attribution_overlap")
    assert len(rows) == 32
    for f in ("verified", "joint"):
        by = {(r["split"], r["method"]): r for r in rows if r["metric"] == f}
        for r in by.values():
            assert 0 <= r["both"] <= min(r["fixed"], r["local"])
            assert r["fixed"] + r["local"] - r["both"] <= r["n"]
        for cell in ("gain", "loss", "both", "neither"):
            for k in ("n", "both", "fixed", "local"):
                assert (
                    sum(by[t, cell][k] for t in ("none", "modal", "nonmodal"))
                    == by["all", cell][k]
                )
        all_ = {k: r for (t, k), r in by.items() if t == "all"}
        assert sum(r["n"] for r in all_.values()) == 500
        for m, cell in (("separate", "gain"), ("equal", "loss")):
            assert all_[cell]["n"] + all_["both"]["n"] == g["all", m][f]
        for m in ("fixed", "local"):
            assert sum(r[m] for r in all_.values()) == g["all", m][f]


def test_outline_projection():
    g = crosscheck("verified_outlines")
    assert len(g) == 15
    for file in ("conditional_garments_scores", "intent_links_scores"):
        for r in read(file):
            if r["method"] == "joint":
                z = g[r["support"], "free"]
                assert all(z[k] == v for k, v in r.items() if k != "method")
    for r in read("outlines_scores"):
        z = g[r["support"], r["method"]]
        assert r["over"] - z["fixed"] + z["harmed"] == z["over"]
        assert all(r[k] == z[k] for k in ("valid", "complete", "matched", "n"))
    overlap = read("verified_outlines_overlap")
    assert len(overlap) == 60
    for tag, size in SIZES.items():
        for a, b in (
            ("relative", "individual"),
            ("relative", "free"),
            ("individual", "free"),
        ):
            d = {
                r["metric"]: r
                for r in overlap
                if (r["support"], r["method"], r["control"]) == (tag, a, b)
            }
            assert sum(z["n"] for z in d.values()) == size
            for f in ("verified", "joint"):
                for cell, r in d.items():
                    assert r["n"] == sum(
                        r[f + "_" + k] for k in ("both", "gain", "loss", "neither")
                    )
                    if cell in ("neither", "loss"):
                        assert r[f + "_gain"] == r[f + "_both"] == 0
                    if cell in ("neither", "gain"):
                        assert r[f + "_loss"] == r[f + "_both"] == 0
                for m, t in ((a, "gain"), (b, "loss")):
                    assert (
                        sum(r[f + "_" + t] + r[f + "_both"] for r in d.values())
                        == g[tag, m][f]
                    )
                    assert d[t]["n"] + d["both"]["n"] == g[tag, m]["complete"]
