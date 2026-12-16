import csv
from pathlib import Path


def read(tag):
    path = (
        Path(__file__).resolve().parents[1] / "reports" / ("supplied_" + tag + ".csv")
    )
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_decomposition():
    scores = {(r["support"], r["method"]): r for r in read("scores")}
    assert len(scores) == 12
    for (s, k), r in scores.items():
        assert (
            r["self_pass"]
            == r["valid"]
            == r["n"]
            == {"complete": 181, "nonmodal": 62, "directed": 44}[s]
        )
        assert (
            r["verified"] + sum(v for t, v in r.items() if t.startswith("fail_"))
            == r["n"]
        )
        assert r["exact_verified"] <= r["verified"] <= r["strict"] <= r["complete"]
        if k == "both":
            assert r["all_pinned"] == r["n"] and r["pinned_over"] == 0
        if s == "directed":
            alt = scores[s, "original" if k == "role" or k == "original" else "both"]
            assert all(v == alt[f] for f, v in r.items() if f != "method")
    pairs = read("pairs")
    assert len(pairs) == 75
    for r in pairs:
        f = r["metric"]
        a = scores[r["support"], r["method"]]
        b = scores[r["support"], r["control"]]
        assert r["higher"] + r["lower"] + r["same"] == r["n"]
        assert a[f] - b[f] == r["higher"] - r["lower"]
