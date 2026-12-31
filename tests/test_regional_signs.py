import numpy as np
import pytest

from experiments.structure import predict_regional_signs as p


def test_split_preserves_class_counts():
    band = np.arange(36) % 4
    panel = np.arange(36) < 15
    r = p.partitions(band, panel)
    assert np.array_equal(r["height"], band < 2)
    assert not np.array_equal(r["height"], r["random"])
    for m in (panel, ~panel):
        assert r["height"][m].sum() == r["random"][m].sum()
    with pytest.raises(ValueError):
        p.partitions([1, 2], panel)


def test_ties_and_rejections():
    a, b, c = {"score": 1}, {"score": 2}, {"failure": "invalid"}
    assert p.choose([a, a, a, a], True) == 0
    assert p.choose([a, a, b, c], False) == 2
    assert p.choose([a, a, b, c], True) == -1


def test_splices():
    mask = [(), (0, 0, 1), (1, 0, 0)]
    search = p.dec.Search(
        [("a",), ("b",), ("a", "b")], [mask, mask, [(), ((2, 2, 2),), ((0, 0, 2),)]]
    )
    bank = [[] for _ in range(7)] + [[([0], [0.0], 3)], [([0], [0.0], 4)]]
    z = np.array([-50.0, 0.0, -8.0, -50.0, 0.0, -1.0, -50.0, 0.0, -1.0])
    w = np.array([-50.0, -8.0, 0.0, -50.0, -1.0, 0.0, -50.0, -1.0, 0.0])
    a, b = [p.old.legal(search, v, v, bank, True) for v in (z, w)]
    paste, fresh = p.construct(
        search,
        bank,
        list(range(9)),
        np.array([False, True, True]),
        a,
        b,
        (z, z),
        (w, w),
        True,
    )
    assert paste == {"failure": "address"}
    assert fresh["picks"] == [1, 1, 1] and fresh["score"] == -2
    both = p.construct(
        search, bank, list(range(9)), np.ones(3, dtype=bool), a, b, (z, z), (w, w), True
    )
    assert both == (b, b)
