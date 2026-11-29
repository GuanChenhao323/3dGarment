import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from native_face_rest_metrics import ordered_chart, project_triangle, slack


def test_material_triangle_uses_warp_vertex_order_for_all_permutations():
    ids = (14, 15, 1043)
    lengths = [0.89, 0.99, 1.36]
    data = dict(zip(((14, 15), (15, 1043), (14, 1043)), lengths))
    for face in itertools.permutations(ids):
        a, b, c = ordered_chart(lengths, ids, face)
        i, j, k = face
        assert (a, b, c) == tuple(
            data[tuple(sorted(edge))] for edge in ((j, k), (i, j), (k, i))
        )


def test_projection_moves_only_the_invalid_inequality_and_retains_positive_area():
    x = np.array([0.88, 0.47, 1.36])
    y = np.array(project_triangle(x))
    assert slack(x) < 0 < slack(y)
    np.testing.assert_allclose(y - x, (y[0] - x[0]) * np.array([1.0, 1.0, -1.0]))
    assert np.isclose(slack(y), 0.02 * x.min())
    np.testing.assert_allclose(project_triangle([3.0, 4.0, 5.0]), [3.0, 4.0, 5.0])
