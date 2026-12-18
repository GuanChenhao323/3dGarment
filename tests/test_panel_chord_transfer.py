import numpy as np
import pytest
from grade_panel_chord_transfer import decision, improves, measure
from panel_chord_transfer import centered, combine, radius, rotate


def test_chords_and_center():
    x = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 3.0]])
    a = x * 2 + 18
    b = x - 100
    z = combine(x, a, b)
    assert all(np.allclose(np.mean(q, axis=0), x.mean(0)) for q in z.values())
    assert np.allclose(z["aligned"], z["scale"])
    y = np.array(z["aligned"])
    assert radius(y) == pytest.approx(1.25 * radius(x))
    assert np.allclose(centered(x) * 1.25, centered(y))
    assert np.allclose(z["shift"], x)
    assert improves(x, y, a) and not improves(x, y, b)
    assert measure(x, a)["unit"] < 1.0e-12 and measure(x, a)["radius"] > 0


def test_rotation():
    assert rotate({0: [(2, "b")], 1: [(3, "p"), (5, "p")]}) == {
        (3, "p"): 5,
        (5, "p"): 3,
    }
    with pytest.raises(ValueError):
        rotate({1: [(3, "p"), (3, "p")]})
    with pytest.raises(ValueError):
        rotate({1: [(3, "p"), (4, "q")]})


def test_decision():
    z = {
        "original": {"vertex": 5, "chord": 10},
        "aligned": {"vertex": 4, "chord": 10},
        "shift": {"vertex": 5},
    }
    assert decision(z)
    z["aligned"]["chord"] = 11
    assert not decision(z)
    z["aligned"]["chord"] = 9
    z["shift"]["vertex"] = 4
    assert not decision(z)


def test_screen_counts():
    import csv
    from pathlib import Path

    def rows(k):
        with Path("reports/panel_chord_" + k + ".csv").open(newline="") as f:
            return [
                {
                    a: int(b) if b.removeprefix("-").isdigit() else b
                    for a, b in x.items()
                }
                for x in csv.DictReader(f)
            ]

    count = {x["support"]: x for x in rows("coverage")}
    e = {(x["support"], x["method"]): x for x in rows("errors")}
    for k, r in count.items():
        assert r["designs"] <= r["different_source"] <= r["valid_draft"] <= r["n"]
        assert (
            max(r["aligned_positive"], r["shift_positive"])
            <= r["scored"]
            <= r["repeat"]
            <= r["eligible"]
            <= r["predicted"]
        )
        assert r["scored"] <= r["correct_local"]
        assert e[k, "original"]["unit_ppm"] == e[k, "scale"]["unit_ppm"]
    for r in rows("contrasts"):
        k = r["support"]
        field = r["metric"] + ("_ppm" if r["metric"] == "unit" else "_um")
        factor = 1 if r["metric"] == "unit" else 1000
        assert (
            abs(
                (e[k, "aligned"][field] - e[k, r["control"]][field]) * factor
                - r["mean_micro"]
            )
            <= factor
        )
        assert r["better"] + r["worse"] <= r["n"] == count[k]["designs"]
    assert rows("gate") == [{"advance": 1}]
