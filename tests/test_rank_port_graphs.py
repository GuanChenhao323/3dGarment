from itertools import product

import numpy as np
import pytest

from experiments.structure import rank_port_graphs as s


def cases():
    slots = "abc"
    options = []
    for p in slots:
        q, r = [x for x in slots if x != p]
        free = ("line", "", 0, 0, 0)
        for u, v in product([None, 0, 3], [None, 0]):
            state = tuple(
                ("line", a, 1, 0, t) if t is not None else free
                for a, t in ((q, u), (r, v))
            )
            options.append((p, state))
        options.append((p, (("arc", q, 1, 0, 0), free)))
        options.append((p, (("arc", p, 1, 1, 3), ("arc", p, -1, 1, 3))))
    return options


def exhaustive(options, factors, x):
    states, signatures, pairs = factors
    out = {}
    for z in product(*(range(len(ids)) for ids in states)):
        if any(l[z[a]] != r[z[b]] for a, b, l, r in pairs):
            continue
        ids = tuple(states[i][t] for i, t in enumerate(z))
        key = tuple(signatures[j] for j in ids)
        if not any(key):
            continue
        score = sum(round(x[j] * s.SCALE) for j in ids if j < len(options))
        out[key] = max(out.get(key, score), score)
    return out


@pytest.mark.parametrize("cycles", [0, 1, 4])
def test_arbitrary_scores_match_brute_force(cycles):
    opts = cases()
    factors = s.factorize(opts)
    rng = np.random.default_rng(103)
    samples = rng.integers(-19, 20, (24, len(opts))) / s.SCALE
    samples[0] = 0
    samples[1] = -1
    for x, y in zip(samples, s.prices(samples, factors, cycles), strict=True):
        truth = exhaustive(opts, factors, x)
        found, _, unfinished = s.search(factors, x, y, k=8)
        assert (
            not unfinished
            and [v for v, _ in found] == sorted(truth.values(), reverse=True)[:8]
        )
        keys = []
        for value, ids in found:
            chosen = {opts[j][0]: s.menus.signature(opts[j][1]) for j in ids}
            key = tuple(chosen.get(p) for p in "abc")
            assert truth[key] == value
            keys.append(key)
        assert len(set(keys)) == len(keys)


def test_no_false_certificate_after_limit():
    opts = cases()
    f = s.factorize(opts)
    v = np.zeros((1, len(opts)))
    found, n, stopped = s.search(f, v[0], s.prices(v, f)[0], k=4, limit=1)
    assert n == 1 and len(found) < 4 and stopped
    with pytest.raises(ValueError, match="reciprocal"):
        s.factorize([("a", (("line", "b", 1, 0, 0),)), ("b", (("line", "", 0, 0, 0),))])
