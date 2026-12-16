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


def test_outline_rows_and_gaps():
    scores = {(r["support"], r["method"]): r for r in read("outlines_scores")}
    assert len(scores) == 15
    old = {
        r["support"]: r
        for r in read("conditional_garments_scores")
        if r["method"] == "joint"
    }
    for (s, k), r in scores.items():
        assert r["n"] == SIZES[s]
        assert r["complete_safe"] <= r["complete"] <= r["valid"] <= r["n"]
        assert r["complete_safe"] <= r["valid"] - r["cut_fail"]
        assert r["matched"] >= r["over"]
        if k == "free":
            assert all(r[f] == old[s][f] for f in ("n", "matched", "complete", "valid"))
    pairs = read("outlines_pairs")
    assert len(pairs) == 120
    for p in pairs:
        q = p["metric"]
        a, b = [scores[p["support"], p[k]] for k in ("method", "control")]
        assert p["higher"] + p["lower"] + p["same"] == p["n"] == a["n"] == b["n"]
        diff = a[q] - b[q]
        if q.endswith("_ppm"):
            assert abs(diff - p["delta_ppm"]) <= 1
        else:
            assert round(diff * 1e6 / p["n"]) == p["delta_ppm"]
            if q not in ("matched", "over"):
                assert p["higher"] - p["lower"] == diff
