import itertools

import numpy as np
import pytest
from audit_ordered_instructions import annotated, match, rings
from boundary_bundles import compile_actions
from decode_boundary_bundles import Decoder
from option_distance import measure
from ordered_dictionary import Library
from score_anonymous_beam import shape


def example():
    d = Decoder(
        [("a",), ("b",), ("c",), ("a", "b"), ("a", "a")],
        [
            [(), (1, 1, 0)],
            [(), (1, 1, 0)],
            [(), (0, 0, 0)],
            [(), ((0, 0, 0), (1, 1, 1)), ((0, 0, 2), (1, 1, 3))],
            [(), ((0, 1, 0),)],
        ],
    )
    bank = [[] for _ in d.groups]
    for j in (7, 8):
        bank[j] = [([0, 0], [0.0, 0.0], 1)]
    bank[10] = [([0], [0.0], 1)]
    return Library(d, bank)


def test_serializations_and_absent_panel():
    lib = example()
    target = annotated(
        ({"a": 3, "b": 3}, [(("a", 0), ("b", 0), 0), (("a", 1), ("b", 1), 1)]),
        ops=[0, 0],
    )
    menu = np.zeros(11, dtype=bool)
    menu[[1, 3, 5, 8, 9]] = True
    got = measure(lib, target, menu)
    assert got["full"]["distance"] == 1
    assert got["panels"]["distance"] == 1
    assert got["pairs"]["distance"] == 0
    assert got["structure"]["missing"] == [4]
    menu[4] = True
    assert measure(lib, target, menu)["full"]["distance"] == 0


@pytest.mark.parametrize("picks", [[1, 3, 4, 7, 9], [1, 2, 5, 6, 10], [1, 3, 5, 8, 9]])
def test_matches_brute_force(picks):
    lib = example()
    dec = lib.dec
    menu = np.zeros(11, dtype=bool)
    menu[picks] = True
    rows = []
    for idx in itertools.product(*(range(len(v)) for v in dec.vocab)):
        ids = dec.offsets[:-1] + idx
        value = dec.A @ np.isin(dec.ind, ids)
        if np.any(value < dec.lo) or np.any(value > dec.hi):
            continue
        actions = compile_actions(
            {k: v[j] for k, v, j in zip(dec.keys, dec.vocab, idx, strict=True)}
        )
        data = shape(actions)
        t = annotated(data, ops=[0] * len(data[1]))
        rows.append((t, rings(t, True), ~menu[ids]))
    assert len(rows) == 6
    for t, ref, _ in rows:
        got = measure(lib, t, menu)
        for key, mask in [
            ("full", np.ones(5, dtype=bool)),
            ("panels", dec.panels),
            ("pairs", ~dec.panels),
        ]:
            assert got[key]["distance"] == min(
                int((cost & mask).sum()) for _, r, cost in rows if match(r, ref) == 4
            )
