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


def test_panel_proxy_tables():
    rows = read("contour_proxy_scores")
    assert len(rows) == 175
    orig = {(r["support"], r["method"]): r["n"] for r in read("panel_swaps_scores")}
    curve = {
        (r["support"], r["metric"]): r["flagged"]
        for r in rows
        if r["method"] == "curve64"
    }
    for r in rows:
        tag, k = r["support"], r["metric"]
        assert r["n"] == orig[tag, k]
        assert r["evaluated"] == (0 if k == "wrong" else r["n"])
        assert r["flagged"] == r["both"] + r["only_this"]
        assert curve[tag, k] == r["both"] + r["only_curve64"]
        assert 0 <= r["only_this"] + r["only_curve64"] + r["both"] <= r["evaluated"]
        if r["method"] == "dense":
            assert r["flagged"] == (r["n"] if k == "panel" else 0)
        if r["method"] == "curve64":
            assert r["only_this"] == r["only_curve64"] == 0
