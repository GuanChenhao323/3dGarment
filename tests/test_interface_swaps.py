import numpy as np
import pytest
import torch
from check_slot_incidence import trace
from grade_interface_swaps import CONTROLS, Support, gate
from train_interface_swaps import actions, combine, groups, rotation, side


def test_interfaces_obey_all_crossing_flags_and_parts():
    keys = [
        ("left_hood",),
        ("wb_back",),
        ("left_hood", "wb_back"),
        ("wb_back", "wb_back"),
    ]
    y = np.array([[1, 1, 2, 3], [1, 2, 2, 7], [1, 1, 3, 3], [0, 2, 0, 4], [0, 1, 0, 5]])
    mask, parts = groups(keys, np.zeros(4), y)
    assert mask.tolist() == [False, True, False, True]
    assert parts == [[0, 1], [2]]
    assert rotation(len(y), parts, 0).tolist() == [1, 0, 2, 3, 4]


def test_names():
    assert side("sl_left_cuff_skirt_b") == 0 and side("pant_r_cuff_b") == 1
    with pytest.raises(ValueError):
        side("accessory")


@pytest.mark.parametrize(
    "k,first,target",
    [
        ("vertical", [0, 1, 6, 7], [0, 3]),
        ("horizontal", [0, 5, 2, 7], [0, 3]),
        ("replay", [4, 5, 6, 7], [2, 3]),
    ],
)
def test_matched_exposure(k, first, target):
    x = torch.arange(8).view(2, 4)
    y = torch.arange(4).view(2, 2)
    a, b = combine(k, x, y, torch.tensor([1, 0]), torch.tensor([False, True]))
    assert a[0].tolist() == first and b[0].tolist() == target
    assert torch.equal(a.sort(0).values, x)
    assert torch.equal(b.sort(0).values, y)


def test_inconsistent_crossing():
    keys = [("a",), ("b",), ("a", "b")]
    vocab = [[[], [0, 1, 0]], [[], [1, 0, 0]], [[], [[1, 0, 1]]]]
    base = np.array([0, 2, 4])
    sizes, pairs = trace(actions(keys, vocab, base, np.array([1, 3, 5])))
    assert len(sizes) == 2 and pairs == [((0, 1), (1, 0), 1)]
    for wrong in ([1, 3, 4], [0, 3, 5], [1, 3, 6]):
        with pytest.raises(ValueError):
            actions(keys, vocab, base, np.array(wrong))


def test_support_ignores_names_preserves_flags_and_multiplicity():
    b = Support()

    def pair(i, f):
        return {i: 3, i + 1: 3}, [((i, 0), (i + 1, 0), f)]

    b.match(pair(3, 0), "train")
    assert b.match(pair(6, 0))[1:] == ("train", "train")
    assert b.match(pair(1, 1), "added")[1:] == ("train", "added")
    t = pair(1, 1)
    t[1].append(((1, 1), (2, 1), 0))
    assert b.match(t)[1:] == ("absent", "absent")


def test_gate_needs_cluster_and_novel():
    scores = [
        {"support": s, "method": k, "exact": 5, "incidence": 5 + int(k == "vertical")}
        for s in ("all", "novel")
        for k in ("vertical", *CONTROLS)
    ]
    pairs = [{"control": "replay", "metric": "incidence", "lo_ppm": 1, "graph_lo": 0}]
    assert not gate(scores, pairs)["draw"]
    pairs[0]["graph_lo"] = 1
    assert gate(scores, pairs)["draw"]
    next(r for r in scores if r["method"] == "local" and r["support"] == "novel")[
        "incidence"
    ] = 6
    assert not gate(scores, pairs)["draw"]
