import numpy as np
import pytest
from check_panel_velocity import partition, project


def test_projection_preserves_momenta_and_removes_only_nonrigid_energy():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(20, 3))
    x[::2, 2] = 2
    v = rng.normal(size=x.shape)
    labels = np.arange(len(x)) % 2
    parts = partition(labels, rng.uniform(0.01, 2, size=len(x)))
    z = project(x, v, parts, "rigid")
    np.testing.assert_allclose(project(x, z, parts, "rigid"), z, atol=1e-12)
    for g, w in parts:
        np.testing.assert_allclose(w @ z[g], w @ v[g], atol=1e-12)
        np.testing.assert_allclose(
            w @ np.cross(x[g], z[g]), w @ np.cross(x[g], v[g]), atol=1e-12
        )
        assert w @ (z[g] ** 2).sum(1) < w @ (v[g] ** 2).sum(1)
        a = np.c_[
            np.repeat(np.eye(3)[None], len(g), 0).reshape(-1, 3),
            np.stack([np.cross(e, x[g]).ravel() for e in np.eye(3)], 1),
        ]
        weights = np.sqrt(np.repeat(w, 3))
        fit = np.linalg.lstsq(a * weights[:, None], v[g].ravel() * weights, rcond=None)[
            0
        ]
        np.testing.assert_allclose(a @ fit, z[g].ravel(), atol=1e-12)


def test_modes_and_singular_panels():
    x = np.arange(18).reshape(6, 3).astype(float)
    p = partition([0, 1, 0, 1, 0, 1], [1] * 6)
    v = x.copy()
    with pytest.raises(ValueError):
        project(x, v, p, "rigid")
    np.testing.assert_allclose(project(x, v, p, "translate"), v[[2, 3, 2, 3, 2, 3]])
    np.testing.assert_array_equal(project(x, v, p, "zero"), np.zeros_like(v))
    np.testing.assert_array_equal(project(x, v, p, "identity"), v)


def test_rigid_spin_and_translation_survive():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    v = np.cross([0.1, 1, 2], x) + [0.1, 0.7, 1.5]
    np.testing.assert_allclose(
        project(x, v, partition([1] * 4, [1, 4, 3, 2]), "rigid"), v, atol=1e-12
    )
