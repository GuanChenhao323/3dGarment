import csv
from pathlib import Path


def rows(tag):
    path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("simultaneous_" + tag + ".csv")
    )
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_all_arms_and_correspondence():
    scores = {(r["support"], r["method"]): r for r in rows("scores")}
    assert len(scores) == 16
    audit = {(x["support"], x["method"], x["metric"]): x for x in rows("pinned_scores")}
    for (tag, k), r in scores.items():
        assert r["n"] == {"all": 500, "unseen": 111}[tag]
        assert (
            sum(
                r[f]
                for f in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            == r["n"]
        )
        assert (
            r["exact_verified"]
            <= r["verified"]
            <= r["strict"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["strict"] <= r["t2"] <= r["valid"]
        assert r["self_verified"] <= min(r["verified"], r["self_pass"])
        for stage in ("draft", "final"):
            a = audit[tag, k, stage]
            assert r["pinned"] == a["pinned"]
            assert r["requests"] == a["requests"]
            assert r[stage + "_bad"] == a["own_over"]
        assert r["pinned_over"] == audit[tag, k, "final"]["ref_over"]
        if k.startswith("joint_"):
            assert r["verified"] == r["self_verified"]
    pairs = rows("pairs")
    assert len(pairs) == 144
    for x in pairs:
        a = scores[x["support"], x["method"]]
        b = scores[x["support"], x["control"]]
        f = x["metric"]
        assert x["higher"] + x["lower"] + x["same"] == x["n"] == a["n"] == b["n"]
        if f.endswith("_ppm"):
            assert abs(a[f] - b[f] - x["delta_ppm"]) <= 1
        else:
            assert round(1e6 * (a[f] - b[f]) / x["n"]) == x["delta_ppm"]
            if f not in ("pinned_over", "nonmodal_hit"):
                assert a[f] - b[f] == x["higher"] - x["lower"]
        assert x["lo_ppm"] <= x["delta_ppm"] <= x["hi_ppm"]
