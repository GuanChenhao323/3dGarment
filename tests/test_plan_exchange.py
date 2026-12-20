from types import SimpleNamespace

import numpy as np
from draw_port_components import footprint
from propose_bundle_graphs import Search
from propose_plan_exchange import exchange, select


def test_filter_both_directions_and_dedup():
    dec = SimpleNamespace(codes=np.array([0, 1, 2, 3, 4, 4, 5]))
    old = [(i,) for i in range(4)]
    pool = {t: [] for t in old}
    pool.update({(4,): [[2, 3]], (5,): [[2, 0]], (6,): [[3, 2]]})
    order = [(0,), (4,), (5,), (6,), (1,), (2,), (3,)]
    assert select(dec, order, pool, old, "anchor") == ([(0,), (5,), (1,), (2,)], 5)
    assert select(dec, order, pool, old, "any") == ([(0,), (4,), (6,), (1,)], 7)


def test_tied_switches_stay_in_original_menu():
    s = Search(
        [("a",), ("b",), ("c",), ("a", "a"), ("b", "b"), ("c", "c")],
        [[(), (1, 1, 0)]] * 3 + [[(), ((0, 1, 0),)]] * 3,
    )
    zero = np.zeros(len(s.groups))
    originals = [
        s.unpack(s.offsets[:-1] + p * 2, zero, zero)
        for p in ([1, 0, 0], [1, 1, 1], [0, 1, 0], [0, 0, 1])
    ]
    z = exchange(s, footprint(s), zero, originals)
    assert len(z["catalog"]) == 7
    for arm in z["methods"].values():
        assert arm["outputs"][0]["picks"] == originals[0]["picks"]
        assert len({tuple(v["picks"]) for v in arm["outputs"]}) == 4
