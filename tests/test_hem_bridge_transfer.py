from types import SimpleNamespace

import numpy as np
import pytest
from hem_bridge_transfer import bridge_guide, cloth_contact


def test_side_from_ring():
    x = np.array([[-5.0, 410, -30], [190, 410, -30], [-5, 410, 30], [190, 410, 30]])
    mesh = SimpleNamespace(
        x=np.vstack([x, x * [-1, 1, 1]]),
        stitch_refs=[],
        seam_pairs=[np.array([[i, i + 2]]) for i in (0, 1, 4, 5)],
        edge_vertices={j: np.arange(j, j + 2) for j in range(0, 8, 2)},
    )
    ids, target = bridge_guide(mesh)
    np.testing.assert_array_equal(ids, [0, 2, 4, 6])
    np.testing.assert_array_equal(target, [0.008, 0.008, -0.008, -0.008])
    mesh.seam_pairs.append(mesh.seam_pairs[0])
    with pytest.raises(ValueError, match="Ambiguous inseam"):
        bridge_guide(mesh)


def test_crossing_without_contact_vertices():
    faces = np.array([[0, 1, 2]], np.int64)
    body = SimpleNamespace(
        vertices=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), faces=faces
    )
    x = np.array([[0.1, 0.1, -2], [0.1, 0.1, 1], [0.5, 0.2, -2]])
    assert cloth_contact(x, faces, body) == 1
    assert cloth_contact(x + 10, faces, body) == 0
