from itertools import product

import numpy as np
import pytest
from boundary_bundles import compile_actions
from check_slot_incidence import signature_key, trace
from profile_energy import features, optimize, penalty, tails
from propose_bundle_graphs import Search


def test_tail_risk_and_unseen_counts():
    p = tails([0.1, 0.9, 0.5], [2, 0, 1])
    assert np.allclose(p[0], [0.9, 0.1])
    assert penalty([1, 0, 1], p) == pytest.approx(0.7)
    assert penalty([3, 1, 1], p) == pytest.approx(3.5)
    with pytest.raises(ValueError):
        tails([1.1], [1])


def test_both_metrics_match_enumeration():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(), (1, 0, 0), (0, 0, 0), (1, 1, 0)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0)), ((2, 0, 1),)],
    ]
    s = Search(keys, vocab)
    candidates = []
    for v in product(*(range(len(u)) for u in vocab)):
        try:
            token = compile_actions(
                {k: opts[j] for k, opts, j in zip(keys, vocab, v, strict=True)}
            )
        except ValueError:
            continue
        d = signature_key(trace(token))
        candidates.append((s.offsets[:-1] + v, d))
    rng = np.random.default_rng(57)
    for scale in [0.0, 0.05, 1.0, 10.0]:
        costs = s.costs(rng.normal(size=len(s.ind)) * scale)
        b = s.decode(-costs[0])["joint"]
        for width in [[1, 1], [1, 2, 1, 1]]:
            a = features(s, len(width))
            for _ in range(5):
                ps = tails(rng.random(sum(width)), width)
                trial = optimize(s, costs, b, a, ps)
                vals = []
                for idx, d in candidates:
                    counts = (
                        [len(d), sum(d) // 2]
                        if len(width) == 2
                        else np.bincount(d, minlength=4)
                    )
                    vals.append(costs[0][idx].sum() + penalty(counts, ps))
                assert trial["objective"] == pytest.approx(min(vals))
                if trial["objective"] == trial["parent_objective"]:
                    assert trial["actions"] == b["actions"]
