import numpy as np
import pytest

from scripts.warp_panel_coordinates import remap


def mesh():
    xy = np.array([[0, 0], [3, 0], [3, 2], [0, 2], [1.2, 0.9]])
    faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    return xy, faces, [0, 1, 2, 3]


def test_preserves_affine_displacements_at_interior_vertex():
    xy, faces, fixed = mesh()
    for linear in (np.eye(2), np.array([[1.1, 0.2], [-0.3, 0.9]])):
        expected = xy @ linear + [4, -2]
        moved, audit = remap(xy, faces, fixed, expected[fixed])
        np.testing.assert_array_equal(moved[fixed], expected[fixed])
        np.testing.assert_allclose(moved, expected)
        assert audit["min_area_ratio"] == pytest.approx(np.linalg.det(linear))
    unchanged, _ = remap(xy, faces, fixed, xy[fixed])
    np.testing.assert_array_equal(unchanged, xy)


def test_rejects_flipped_panel():
    xy, faces, fixed = mesh()
    with pytest.raises(ValueError, match="inverted"):
        remap(xy, faces, fixed, xy[fixed] * [-1, 1])
