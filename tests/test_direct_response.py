import numpy as np
import pytest

from experiments.assembly.direct_response import isolate, mask, vote
from sewable.pipeline import xpbd_warp


def test_mask_and_virtual_nodes():
    nodes = np.arange(9)
    a, b = np.array([0, 1, 3]), np.array([4, 5, 6])
    assert mask(nodes, a, b).tolist() == [0, 1, 0, 3, 4, 5, 6, 0, 0]
    nodes[6] = 3
    with pytest.raises(ValueError, match="adjacency"):
        mask(nodes, a, b)


def test_only_persistent_pairs_vote():
    a = {"outcome": "survived", "direct": 1}
    b = {"outcome": "survived", "direct": 0}
    c = {"outcome": "resolved", "direct": 2}
    assert vote([c]) == "other"
    assert vote([b, c]) == "absent"
    assert vote([a, b]) == "mixed"
    assert vote([a, c]) == "active"


def test_original_kernel_isolated_from_unrelated_contact():
    wp = xpbd_warp.wp
    wp.init()

    def array(x, t):
        return wp.array(np.array(x), dtype=t, device="cpu")

    def zeros(n, t):
        return wp.zeros(n, dtype=t, device="cpu")

    x = array(
        [
            [0.0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0.2, 0.2, -0.001],
            [0.3, 0.2, 0.1],
            [0.2, 0.3, 0.1],
            [0.6, 0.1, 0.001],
        ],
        wp.vec3,
    )
    xs = wp.clone(x)
    xs.numpy()[3, 2] = 0.01
    before = x.numpy().copy()
    faces = np.arange(6, dtype=np.int32).reshape(2, 3)
    grid = wp.HashGrid(16, 16, 16, device="cpu")
    grid.build(x, 1.5)
    p = [
        x,
        xs,
        array(np.ones(7), float),
        *[array(v, int) for v in faces.T],
        array(np.arange(7), int),
        grid.id,
        1.5,
        0.005,
        zeros(7, wp.vec3),
        zeros(7, float),
        zeros(1, int),
    ]
    wp.launch(xpbd_warp.k_self_vertex_triangle, 2, p, device="cpu")
    c = p[-2].numpy().copy()
    assert c[6] > 0
    result = isolate(wp.launch, p, faces, [0, 1])
    assert result["direct"] == 1 and result["separated"] == 1
    np.testing.assert_array_equal(before, x.numpy())
    np.testing.assert_array_equal(c, p[-2].numpy())
