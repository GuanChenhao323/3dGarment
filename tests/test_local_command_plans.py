import itertools

import numpy as np
import pytest

from experiments.structure import local_command_plans as x


def test_bounded_aggregate_with_reversed_stitch_order():
    bank = [[([0, 5], [], 1), ([1, 6], [], 1)]]
    visible = np.array([[0, 0, 0, 1, 0], [0, 1, 0, 0, 0]], dtype=float)
    prob = {
        "visible": visible,
        "context": np.full_like(visible, 0.2),
        "structure": np.flip(visible, axis=0),
    }
    slots = [(0, 0, 1), (0, 0, 0)]
    d = x.corrections([0], bank, slots, prob)
    np.testing.assert_allclose(d["visible"][0], [0.5, 0.5])
    np.testing.assert_allclose(d["central"][0] + d["context"][0], d["visible"][0])
    with pytest.raises(ValueError):
        x.corrections([0], bank, slots[:1], prob)
    with pytest.raises(ValueError):
        x.corrections([0], bank, slots * 2, prob)


def test_local_bonuses_against_exhaustive_scores():
    rng = np.random.default_rng(1212)
    for _ in range(15):
        w = np.log(rng.dirichlet(np.ones(4)))
        menus = [np.log(rng.dirichlet(np.ones(j), 4)) for j in (1, 2, 3, 4)]
        d = [rng.uniform(-1, 1, m.shape[1]) for m in menus]
        paths = itertools.product(*(range(m.shape[1]) for m in menus))

        def score(ix, w=w, menus=menus, d=d):
            return x.law.value(w, menus, ix) + sum(
                a[i] for a, i in zip(d, ix, strict=True)
            )

        assert x.combine(w, menus, d) == max(paths, key=score)
