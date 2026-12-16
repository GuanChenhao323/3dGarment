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


def test_degree_totals():
    results = {(r["support"], r["method"]): r for r in read("degree_scores")}
    assert len(results) == 15
    for (s, k), r in results.items():
        assert r["n"] == SIZES[s]
        assert (
            0
            <= r["exact"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["degrees"]
            <= r["both"]
            <= min(r["panels"], r["stitches"])
            <= r["valid"]
            <= r["n"]
        )
        assert r["fewer"] + r["extra"] + r["stitches"] == r["valid"]
    for r in read("conditional_scores"):
        if r["method"] == "joint":
            v = results[r["support"], "joint"]
            assert all(v[k] == x for k, x in r.items())
    pairs = read("degree_pairs")
    assert len(pairs) == 150
    for r in pairs:
        a, b = [results[r["support"], r[k]] for k in ("method", "control")]
        diff = a[r["metric"]] - b[r["metric"]]
        assert diff == r["higher"] - r["lower"]
        assert a["n"] == b["n"] == r["n"] == r["higher"] + r["lower"] + r["tied"]
        assert round(diff * 1e6 / r["n"]) == r["ppm"]
        assert r["lo_ppm"] <= r["ppm"] <= r["hi_ppm"]
