from itertools import product

import numpy as np
import pytest
from audit_ratio_assembly import hierarchy, split_valid, switch_decisions
from draw_port_components import components, footprint
from propose_bundle_graphs import Search


def test_two_loops_enumeration():
    s = Search(
        [("a",), ("b",), ("c",), ("a", "a"), ("b", "b"), ("c", "c")],
        [[(), (1, 1, 0)]] * 3 + [[(), ((0, 1, 0),)]] * 3,
    )
    ports = footprint(s)
    a = s.offsets[:-1] + [1, 0, 0, 1, 0, 0]
    b = s.offsets[:-1] + 1
    _, parts = components(a, b, ports, s.panels)
    assert len(parts) == 2
    valid = []
    for q in product(*[set(t) for t in zip(a, b, strict=True)]):
        lhs = s.A @ np.isin(s.ind, q).astype(int)
        ok = bool((lhs >= s.lo).all() and (lhs <= s.hi).all())
        assert split_valid(a, b, parts, np.array(q)) == ok
        if ok:
            valid.append(q)
    assert len(valid) == 4
    assert {tuple(c) for c in switch_decisions(s, ports, a, b)} == set(valid) - {
        tuple(a),
        tuple(b),
    }


def test_subset_and_direction():
    box = {(1, 3), (0, 1, 3), (1, 2, 3), (0, 1, 2, 3)}
    z = hierarchy(box, {(1, 3)})
    assert z == {
        "first_min": 3,
        "parents": 2,
        "first_pair": 0,
        "single": 1,
        "first_single": 0,
    }
    with pytest.raises(ValueError):
        hierarchy(box - {(1, 2, 3)}, set())
    with pytest.raises(ValueError):
        hierarchy(box, {(0, 1)})
