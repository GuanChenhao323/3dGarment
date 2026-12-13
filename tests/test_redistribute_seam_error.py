import pytest
from free_boundary_lengths import restore
from redistribute_seam_error import extend, upper
from solve_local_seam_graph import residual

from tests.test_free_boundary_lengths import sample


def test_caps_cover_displacements():
    p, ops = sample()
    assert upper(p, ops[0], 3) == 3
    assert upper(p, ops[0], 4) == pytest.approx(70.00001)
    t = ["gather", ("b", 0), ("a", 0), 1.5]
    assert upper(p, t, 5) == pytest.approx(120 - 110 / 1.5 + 1e-5)


def test_swap_preserves_satisfied_gather():
    p, ops = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.3]
    trial = extend(
        p, [t, ops[1]], {"status": "ok", "step": {"factor": 0.0, "solution": None}}
    )
    assert trial["gain"] == 1
    q = restore(p, **trial["event"]["step"])
    assert residual(q, t) < 1e-5
