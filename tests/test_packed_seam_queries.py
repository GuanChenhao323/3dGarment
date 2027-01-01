from itertools import product

import numpy as np
import pytest

from experiments.structure import packed_seam_queries as core


def test_states_exact_and_nonempty():
    rng = np.random.default_rng(1212)
    for n in range(2, 8):
        options = np.asarray(
            [v for v in product(range(3), repeat=n) if v.count(1) == v.count(2) > 0]
        )
        for values in [
            rng.normal(size=(n, 3)),
            rng.integers(-1, 2, (n, 3)),
            np.zeros((n, 3)),
            np.tile([1.0, 0.0, 0.0], (n, 1)),
        ]:
            got = core.balance(values)
            assert (options == got).all(1).any()
            assert values[np.arange(n), got].sum() == pytest.approx(
                values[np.arange(n), options].sum(1).max()
            )


def test_partition_exact():
    rng = np.random.default_rng(1212)
    for n in range(3, 12):
        options = []
        for mask in product(range(2), repeat=n - 1):
            ends = np.flatnonzero([*mask, 1]) + 1
            if np.diff(np.r_[0, ends]).min() >= 3:
                options.append(ends.tolist())
        for v in [rng.normal(size=n), np.ones(n), np.zeros(n), -np.ones(n)]:
            got = core.partition(v).tolist()
            assert got in options
            assert v[np.asarray(got) - 1].sum() == pytest.approx(
                max(v[np.asarray(k) - 1].sum() for k in options)
            )


def test_global_not_greedy():
    inputs = core.encode([4], [((0, 0), (0, 2), 0, 0), ((0, 1), (0, 3), 1, 0)])
    inputs[2][:2, 2:] = [[9, 8], [7, 0]]
    assert core.decode(*inputs) == (
        [4],
        [((0, 0), (0, 3), 0, 0), ((0, 1), (0, 2), 1, 0)],
    )


def test_transport():
    sizes = [5, 3, 4]
    links = [
        ((2, 2), (0, 0), 1, ["ease", 1, 0.033]),
        ((0, 1), (2, 1), 0, ["gather", 0, 1.35]),
        ((0, 4), (0, 3), 1, 0),
    ]
    x = core.decode(*core.encode(sizes, links))
    assert x == (sizes, sorted(links))
    p = core.compile_plan(*x)
    assert len(p["actions"]) == 15 and len(p["operations"]) == 3


def test_invalid():
    with pytest.raises(ValueError):
        core.encode([3], [((0, 0), (0, 0), 0, 0)])
    with pytest.raises(ValueError):
        core.balance([[0, 0, np.nan], [1, 0, 0]])
    with pytest.raises(ValueError):
        core.partition([1, 1])
    with pytest.raises(ValueError):
        core.decode(*core.encode([3], [((0, 0), (0, 1), 0, ["gather", 0, 0.4])]))
