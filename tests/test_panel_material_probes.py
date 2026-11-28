import numpy as np

from scripts.panel_material_probes import panel_probes


def test_follows_affine_material_point_in_both_sewing_directions():
    flat = np.array([[0.0, 0], [100, 0], [100, 40], [0, 40]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    transform = np.array([[1.0, -2, 0], [0.5, 0, 1.0]])
    world = flat @ transform + [10, 20, 30]
    for boundary, t in (([0, 1], 0.25), ([1, 0], 0.75)):
        field = panel_probes(flat, faces, world, boundary, [0], [t])
        for offset, xyz in field.items():
            np.testing.assert_allclose(
                xyz[0], np.array([25, offset]) @ transform + [10, 20, 30]
            )


def test_stops_before_cutout_even_if_endpoint_is_back_inside_panel():
    # Two material rectangles share the same line of sight across a gap.
    flat = np.array(
        [[0.0, 0], [40, 0], [40, 10], [0, 10], [0, 20], [40, 20], [40, 40], [0, 40]]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    world = np.c_[flat, np.zeros(len(flat))]
    field = panel_probes(flat, faces, world, [0, 1], [0], [0.5])
    np.testing.assert_allclose(field[5], [[20, 5, 0]])
    assert np.isnan(field[15]).all() and np.isnan(field[30]).all()


def test_keeps_welded_seam_when_adjacent_triangle_collapsed():
    flat = np.array([[0.0, 0], [40, 0], [40, 40], [0, 40]])
    world = np.c_[flat, np.zeros(len(flat))]
    field = panel_probes(flat, [[0, 2, 3]], world, [0, 1], [0], [0.5])
    np.testing.assert_allclose(field[0], [[20, 0, 0]])
    assert all(np.isnan(field[d]).all() for d in (5, 15, 30))
