import numpy as np
import pytest

from experiments.structure.projection_barriers import relaxed
from sewable.core.geometry import CubicBezier, Line, QuadBezier


def test_line_box():
    assert relaxed(Line([0, 0], [50, 0])) == (30.0, 70.0)
    assert relaxed(Line([0, 0], [2, 1]))[0] == 0
    with pytest.raises(ValueError):
        relaxed(Line([0, 0], [1, 1]), -1)


@pytest.mark.parametrize(
    "edge",
    [
        QuadBezier([0, 0], [4, 70], [40, 1]),
        CubicBezier([0, 0], [20, 1], [40, 2], [90, 3]),
    ],
)
def test_corner_envelope(edge):
    rng = np.random.default_rng(45)
    original = np.array(edge.pts)
    lo, hi = relaxed(edge)
    assert np.allclose(original, edge.pts)
    assert np.allclose(relaxed(edge, 0), edge.length())
    for _ in range(100):
        v = rng.normal(size=original.shape)
        v *= 10 * rng.random((len(v), 1)) / np.abs(v).sum(axis=1, keepdims=True)
        new = type(edge)(*(original + v))
        assert lo <= new.length() <= hi


def test_category_partition():
    from tests.test_plan_evidence_tables import read

    causes = {r["scope"]: r for r in read("projection_causes")}
    seams = {(r["scope"], r["kind"]): r for r in read("barrier_seams")}
    for v in read("barrier_designs"):
        k = v["scope"]
        z = causes[k]
        assert v["screen"] == z["screen"]
        assert v["free"] + v["fixed"] + v["closure"] + v["coupled"] == z["outside"]
        w = seams[k, "all"]
        assert w["fixed_designs"] == v["free"] + v["fixed"]
        assert w["free_designs"] == v["free"] and w["closure_designs"] == v["closure"]
        for col in ("total_seams", "free_seams", "fixed_seams", "closure_seams"):
            assert w[col] == sum(
                seams[k, kind][col] for kind in ("seam_equal", "ease", "gather")
            )
        assert w["free_seams"] <= w["fixed_seams"] <= w["total_seams"]
