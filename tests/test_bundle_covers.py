from itertools import product

import numpy as np
import pytest
from audit_bundle_counts import compare
from boundary_bundles import compile_actions
from bundle_covers import aggregate, enumerate_covers, graph
from decode_boundary_bundles import Decoder


def test_neighbor_and_loop_cancellation():
    panels = {("a",): (1,), ("b",): (1,)}
    x = {**panels, ("a", "b"): [1, 2], ("a", "a"): [1]}
    y = {**panels, ("a", "b"): [1], ("b", "b"): [1, 2]}
    a = compare(x, y, {("a", "b"): {1}, ("b", "b"): {2}})
    assert a["phase"] == "same_total"
    assert a["cause"] == "self+parallel"
    assert a["fields"]["self_missing"] == 2 and a["fields"]["parallel_extra"] == 1
    assert not a["fields"]["unsupported"]
    b = compare(panels, y, {})
    assert b["cause"] == "self+neighbor" and b["fields"]["unsupported"] == 2
    assert compare({}, y, {})["phase"] == "wrong_set"


def toy():
    masks = [
        (),
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (1, 1, 1),
        (0, 1, 1),
        (1, 0, 0, 0),
    ]
    return Decoder(
        [("a",), ("b",), ("a", "a"), ("a", "b")],
        [
            masks,
            masks,
            [(), ((1, 2, 0),)],
            [(), ((0, 0, 0),), ((0, 0, 1),), ((1, 0, 0),), ((0, 0, 0), (1, 1, 1))],
        ],
    )


def exhaustive(dec, z):
    out = {}
    for ids in product(
        *[
            range(int(len(k) == 1), len(opts))
            for k, opts in zip(dec.keys, dec.vocab, strict=True)
        ]
    ):
        try:
            compile_actions(
                {k: o[t] for k, o, t in zip(dec.keys, dec.vocab, ids, strict=True)}
            )
        except ValueError:
            continue
        out[ids] = sum(z[dec.offsets[:-1] + ids])
    return out


@pytest.mark.parametrize("seed", range(6))
def test_top_covers_and_costs(seed):
    dec = toy()
    z = np.random.default_rng(seed).normal(size=len(dec.groups))
    e = exhaustive(dec, z)
    best = max(e, key=e.get)
    for fixed in (True, False):
        valid = {
            k: e[best] - v
            for k, v in e.items()
            if not fixed or bool(k[-1]) == bool(best[-1])
        }
        found, status = enumerate_covers(dec, z, best, fixed)
        assert status["stop"] == "exhausted"
        assert found == pytest.approx(valid)
        for n in [1, 2, 5]:
            top, _ = enumerate_covers(dec, z, best, fixed, limit=n)
            assert set(top) == set(sorted(valid, key=valid.get)[:n])
        part, _ = enumerate_covers(dec, z, best, fixed, cap=1, budget=1)
        assert best in part and set(part) <= set(valid)


def test_vote_and_tie():
    dec = toy()
    a, b, c = (4, 4, 0, 4), (2, 2, 0, 1), (2, 2, 0, 2)

    def key(t):
        return graph(dec, t)

    assert aggregate({a: 0, b: 0}, a, key, 1) == a
    assert aggregate({a: 0, b: 1, c: 1}, a, key, 1) == a
    assert aggregate({a: 0, b: 1, c: 1}, a, key, 3) == b
    assert aggregate({a: 0, b: 0.5, c: 0.3}, a, key, 1) == c
