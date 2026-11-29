from itertools import pairwise

import numpy as np
import pytest

from scripts.drape_muslin_coupon import (
    set_sewn_metric,
    strip_mesh,
    tilted_profile_range,
)
from sewable.pipeline.xpbd import (
    XPBDConfig,
    build_constraints,
    free_line_data,
    project_free_line,
)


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


def test_free_receiving_line_preserves_bends_and_mass_center():
    mesh, short, _, _ = strip_mesh(180, 25, "marked", 10, 0, 8)
    cs = build_constraints(mesh, XPBDConfig())
    line = free_line_data(mesh, cs, short)
    x = cs.x0.copy()
    x[short, 0] *= 1.12
    x[short, 1] += 0.02 * np.sin(40 * x[short, 0])
    before = x.copy()
    project_free_line(x, line, cs.x0)
    edges = np.diff(x[short], axis=0)
    original = np.diff(before[short], axis=0)
    np.testing.assert_allclose(np.linalg.norm(edges, axis=1), line[1])
    np.testing.assert_allclose(np.cross(edges, original), 0, atol=1e-14)
    assert np.all(np.sum(edges * original, axis=1) > 0)
    np.testing.assert_allclose(
        np.average(x[short] - before[short], weights=line[2], axis=0), 0, atol=1e-14
    )
    other = np.ones(len(x), dtype=bool)
    other[short] = False
    np.testing.assert_array_equal(x[other], before[other])
    with pytest.raises(ValueError, match="free"):
        free_line_data(mesh, build_constraints(mesh, XPBDConfig(), [short[0]]), short)


def test_coupon_allowance_and_stitch_density_keep_the_measured_panels_and_notches():
    setup = (180, 25, "marked", 10, 0)
    opts = {"allowance": 8, "layer_gap": 4, "stitch_pitch": 2.54}
    dense, si, li, marks = strip_mesh(*setup, **opts)
    sparse, _, _, _ = strip_mesh(*setup, **opts, stitch_stride=4)
    other, _, _, _ = strip_mesh(*setup, **opts, upper="long")
    for m in (sparse, other):
        np.testing.assert_array_equal(m.faces, dense.faces)
        np.testing.assert_array_equal(m.rest_2d, dense.rest_2d)
    np.testing.assert_array_equal(sparse.x, dense.x)
    np.testing.assert_allclose(
        other.x[:, 1] - dense.x[:, 1], np.where(dense.vertex_panel == 1, 4, -4)
    )
    for p, ids, extent in [(0, si, (-100, 8)), (1, li, (-8, 100))]:
        pieces = dense.rest_2d[dense.vertex_panel == p]
        np.testing.assert_allclose([pieces[:, 1].min(), pieces[:, 1].max()], extent)
        np.testing.assert_allclose(dense.rest_2d[ids, 1], 0)
        x = dense.rest_2d[ids, 0]
        np.testing.assert_allclose([x[marks[0]] - x[0], x[-1] - x[marks[1]]], 30)
        for m in (dense, sparse):
            assert set(ids[[0, *marks, -1]]).issubset(m.seam_pairs[0][:, p])
    assert len(dense.seam_pairs[0]) == len(si) > len(sparse.seam_pairs[0])
    np.testing.assert_array_equal(dense.seam_pairs[0], np.column_stack((si, li)))


def test_free_line_warp_cpu_matches_numpy_on_bent_segments():
    wp = pytest.importorskip("warp")
    from sewable.pipeline.xpbd_warp import k_project_free_line

    mesh, short, _, _ = strip_mesh(180, 25, "marked", 10, 0, 8)
    cs = build_constraints(mesh, XPBDConfig())
    ids, lengths, masses = free_line_data(mesh, cs, short)
    bent = cs.x0.copy()
    bent[ids, 0] *= 1.12
    bent[ids, 1] += 0.02 * np.sin(40 * bent[ids, 0])
    values = [
        (bent, wp.vec3),
        (cs.x0, wp.vec3),
        (ids, wp.int32),
        (lengths, wp.float32),
        (masses, wp.float32),
    ]
    arrays = [wp.array(value, dtype=dtype, device="cpu") for value, dtype in values]
    project_free_line(bent, (ids, lengths, masses), cs.x0)
    wp.launch(k_project_free_line, 1, arrays, device="cpu")
    np.testing.assert_allclose(arrays[0].numpy(), bent, atol=1e-7)


def test_section_detrending_removes_tilt_and_is_invariant_to_retessellation():
    x = np.array([0.0, 1.0, 3.0, 4.0])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    flat = np.column_stack([x, y])
    angle = np.deg2rad(25)
    rotated = np.c_[
        x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)
    ]
    line = np.column_stack([x, 2 * x + 3])

    def segments(points):
        return np.stack([points[:-1], points[1:]], axis=1)

    assert tilted_profile_range(segments(line))[0] < 1e-12
    assert tilted_profile_range(segments(flat))[0] == pytest.approx(1)
    added = np.insert(rotated, 1, rotated[:2].mean(axis=0), axis=0)
    np.testing.assert_allclose(
        tilted_profile_range(segments(added)), tilted_profile_range(segments(rotated))
    )
