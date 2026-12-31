import numpy as np

from experiments.structure import grade_rank_mask_energy as g


def test_unavailable_pair_of_supported_masks():
    mask = {"a": [(1, 0), (1, 0, 0)], "b": [(1, 0), (1, 0, 0)]}
    src = {p: m[0] for p, m in mask.items()}
    fac = {2: (("a", "b"), np.array([[1, 2], [3, -1]]))}
    needs = {"a": (2,), "b": (2,)}
    assert g.align(mask, fac, src, needs, False) == {"a": 1, "b": 1}
    assert g.align(mask, fac, src, needs, True) is None
    needs["a"] = (1,)
    assert g.align(mask, fac, src, needs, True) == {"a": 0, "b": 1}


def test_rotation_across_first_edge():
    masks = {"x": [(1, 1, 0), (0, 1, 1), (1, 0, 1)]}
    src = {"x": masks["x"][1]}
    assert g.align(masks, {}, src, {"x": (0, 1)}, True) == {"x": 1}
    assert g.align(masks, {}, src, {"x": (1, 0)}, True) == {"x": 2}
