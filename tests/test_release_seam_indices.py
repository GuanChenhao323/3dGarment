from pathlib import Path

import numpy as np
import pytest


def test_uv_welding_preserves_material_points_that_separate_in_the_drape(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from trace_released_seam_reference import weld_export

    rest = np.array([[0.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
    final = rest.copy()
    final[2, 2] = 1
    faces = np.array([[0, 3, 4], [2, 4, 3]])
    _, recovered, indices = weld_export(rest, final, faces, faces, 4)
    np.testing.assert_equal(recovered, final[[0, 2, 3, 4]])
    np.testing.assert_equal(indices, [[0, 2, 3], [1, 3, 2]])
    with pytest.raises(ValueError, match="material label count"):
        weld_export(rest, final, faces, faces, 3)
    with pytest.raises(ValueError, match="different indexing"):
        weld_export(rest, final, faces, faces[::-1], 4)
