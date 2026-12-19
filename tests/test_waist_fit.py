import numpy as np
from waist_fit import clearance, torso

from sewable.pipeline.body import procedural_body


def test_clearance_detects_edge_interiors():
    x = np.array([[-2, 0.5], [2, 0.5], [2, 3], [-2, 3], [-2, 3]])
    assert np.linalg.norm(x, axis=1).min() > 1
    assert clearance(x, [0, 0], 1) == -0.5
    assert clearance(x, [0, -0.5], 1) == 0


def test_exact_torso_envelope():
    centers, lo, hi, r, bound = torso(procedural_body())
    assert (lo, hi, r) == (960, 1350, 125)
    assert np.isclose(bound, 240 + 250 * np.pi)
    rect = np.array([[-185, -125], [185, -125], [185, 125], [-185, 125]])
    assert all(clearance(rect, c, r) == 0 for c in centers)
