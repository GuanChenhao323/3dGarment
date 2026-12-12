import sys
from pathlib import Path

import pytest

from sewable.check.seamline import seam_line_residual
from tests.test_edge_program import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_mate_length import fit, observations
from project_mate_length import diagnostic, interval, learned, metrics, project


@pytest.mark.parametrize(
    "kind,factor", [("ease", 0.05), ("gather", 1.5), ("seam_equal", 1.0)]
)
@pytest.mark.parametrize("side", [True, False])
def test_interval_is_the_inverse_of_directed_residual(kind, factor, side):
    lo, hi = interval(135.0, kind, side, factor, 2.99)
    for v in (lo, hi, lo - 0.01, hi + 0.01, 0.0, 135.0, 179.0):
        a, b = (135, v) if side else (v, 135)
        assert (lo <= v <= hi) == (seam_line_residual(kind, a, b, factor) <= 2.990001)


def test_interval_ensemble_preserves_closest_optimum():
    assert project(20, []) == 20
    assert project(9, [(2, 4), (8, 11)]) == 8
    assert project(6, [(2, 4), (8, 11)]) == 6
    assert project(2, [(1, 10), (4, 8), (6, 12)]) == 6


def test_predictions_independent_of_future_geometry_and_grading():
    obj = sample("program")
    table = fit([obj])
    x, y = list(observations(obj))[-1]
    guesses, _ = learned(table, x)
    wrong = y._replace(kind="seam_equal", factor=1)
    for k, v in guesses.items():
        assert diagnostic(table, x, wrong)[k] == v
    assert guesses["vote"] == 125
    assert metrics(100, 100, y)["valid"] == 0
    assert metrics(100, 125, y)["hit"] == 0
