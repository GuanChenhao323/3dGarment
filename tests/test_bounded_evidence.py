from collections import Counter

from grade_bounded_centers import tables
from verify_relative_outlines import METRICS


def test_comparison_signs_and_counts():
    rows = []
    # Number of successes identifies each arm independently.
    rates = {"free": 0, "shape": 1, "graph": 2, "bounded_shape": 3, "bounded_graph": 4}
    for i in range(4):
        scores = {k: dict.fromkeys(METRICS, int(i < n)) for k, n in rates.items()}
        rows.append(
            {
                "scores": scores,
                "raw": scores,
                "reason": "panel",
                "tags": ["all"],
                "target": str(i),
            }
        )
    result = tables(rows, True)
    assert Counter(r["method"] for r in result["scores.csv"]) == Counter(rates.keys())
    assert {r["method"]: r["verified"] for r in result["scores.csv"]} == rates
    test = {
        (r["method"], r["control"]): r
        for r in result["pairs.csv"]
        if r["metric"] == "verified"
    }
    assert len(test) == 6
    for a, b in (
        ("bounded_graph", "graph"),
        ("bounded_graph", "bounded_shape"),
        ("bounded_shape", "shape"),
        ("bounded_graph", "free"),
    ):
        assert test[a, b]["higher"] == rates[a] - rates[b]
        assert test[a, b]["lower"] == 0
        assert test[a, b]["delta_ppm"] == 250000 * (rates[a] - rates[b])
    assert len(result["transitions.csv"]) == 30
    assert len(result["overlap.csv"]) == 24
