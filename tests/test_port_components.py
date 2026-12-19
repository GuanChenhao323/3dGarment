import numpy as np
import pytest
from draw_port_components import choose, components, footprint
from propose_bundle_graphs import Search


def test_switch_two_subgraphs_preserves_all_port_balances():
    d = Search(
        [("a",), ("b",), ("c",), ("d",), ("a", "b"), ("c", "d")],
        [[(), (1, 0, 0)]] * 4 + [[(), ((0, 0, 0),)]] * 2,
    )
    base = d.offsets[:-1]
    whole, parts = components(base, base + 1, footprint(d), d.panels)
    assert len(whole) == 6 and len(parts) == 2
    for change in parts:
        assert len(change) == 3
        row = base.copy()
        for g, j in change:
            row[g] = j
        z = d.A[:, row].sum(1).A1
        assert np.all(d.lo <= z) and np.all(z <= d.hi)


def test_partner_exchange_without_changed_panel_masks():
    ports = [frozenset(v) for v in ("ab", "", "cd", "", "", "ac", "", "bd")]
    whole, pieces = components(
        np.arange(0, 8, 2), np.arange(1, 8, 2), ports, [False] * 4
    )
    assert pieces == [whole]
    with pytest.raises(ValueError):
        components([0, 2, 4, 6], np.array([1, 3, 5, 6]), ports, [False] * 4)


def test_keep_one_realization_per_graph():
    opts = {
        1: {"graph": "a", "score": 3, "sum": -2},
        2: {"graph": "a", "score": 3, "sum": -1},
        3: {"graph": "b", "score": 1, "sum": -4},
    }
    assert choose(opts, "score", 3) == [2, 3]
