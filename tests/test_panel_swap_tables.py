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


def test_panel_cycles():
    data = read("panel_swaps_scores")
    original = {
        r["support"]: r for r in read("gap_first_scores") if r["method"] == "joint"
    }
    held = {(r["support"], r["method"]): r["complete"] for r in read("outlines_scores")}
    for tag, n in SIZES.items():
        part = {r["method"]: r for r in data if r["support"] == tag}
        assert len(part) == 6
        assert sum(r["n"] for r in part.values()) == n
        for k, r in part.items():
            assert r["n"] == original[tag][k]
            assert 0 <= r["both"] <= min(r["relative"], r["individual"])
            assert r["relative"] + r["individual"] - r["both"] <= r["n"]
        for m in ("relative", "individual"):
            assert sum(r[m] for r in part.values()) == held[tag, m]
        z = part["panel"]
        assert z["moved"] >= 2 * z["cycles"] >= 2 * z["n"]
        assert z["swap"] + z["multi"] + z["long"] >= z["n"]
        assert (
            0
            <= z["reversed"]
            <= z["neighbor"]
            <= z["swap_clean"]
            <= z["swap"]
            <= z["n"]
        )
        assert (
            z["reversed"]
            <= z["clean_reversed"]
            <= z["swap_clean"]
            <= z["n"] - z["edge_excess"]
        )
