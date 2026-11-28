from itertools import pairwise

import numpy as np
import pytest

from scripts.drape_muslin_coupon import set_sewn_metric, strip_mesh
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


@pytest.mark.parametrize("mode", ["uniform", "marked"])
@pytest.mark.parametrize("excess", [0, 25])
@pytest.mark.parametrize("target", ["cut", "receiving", "midpoint"])
def test_sewn_metric_preserves_material_and_sets_both_seam_arcs(mode, excess, target):
    mesh, short, long, _ = strip_mesh(180, excess, mode, 10, 0, 8)
    cfg = XPBDConfig()
    cut = build_constraints(mesh, cfg)
    set_sewn_metric(mesh, short, long, target, 8)
    sewn = build_constraints(mesh, cfg)
    for attr in (
        "mass",
        "inv_mass",
        "stretch_alpha",
        "shear_alpha",
        "bend_alpha",
        "x0",
    ):
        np.testing.assert_array_equal(getattr(cut, attr), getattr(sewn, attr))
    lengths = dict(
        zip(map(tuple, sewn.stretch_idx), sewn.stretch_rest * 1000, strict=True)
    )
    if excess == 0:
        assert not mesh.elastic_lengths_mm
    expected = {
        "cut": [180, 180 + excess],
        "receiving": [180, 180],
        "midpoint": [180 + excess / 2] * 2,
    }
    np.testing.assert_allclose(
        [sum(lengths[p] for p in pairwise(ids)) for ids in (short, long)],
        expected[target],
    )
    for i, j in mesh.elastic_lengths_mm:
        assert min(abs(mesh.rest_2d[[i, j], 1])) < 8
