from itertools import combinations, product

import pytest

from experiments.structure.rank_transfer import (
    forced,
    limits,
    pairs,
    ranks,
    render,
    transfer,
)


def example():
    return (
        {"a": 6, "b": 4, "x": 3},
        [(("a", 1), ("b", 2), 0), (("a", 4), ("a", 2), 1)],
    )


def test_rank_loop_and_votes():
    m, e = ranks(example())
    assert render(m, e) == example()
    assert e[1] == (("a", 2), ("a", 1), 1)
    alt = {**m, "a": (7, (0, 1, 6)), "x": (5, ())}
    b = {**alt, "b": (3, (0,))}
    pool = {"joint": m, "kind": b, "directed": alt, "occupancy": b}
    z = transfer("joint", pool)
    assert z["vote"] == {**m, "a": alt["a"]}
    assert z["kind"]["b"] == b["b"]
    pool["kind"] = {"a": (3, (1,))}
    assert transfer("joint", pool)["vote"] == m
    with pytest.raises(ValueError):
        ranks(({"a": 3}, [(("a", 0), ("a", 0), 1)]))


def test_monotone_bound_exhaustively():
    m, e = ranks(example())
    pool = {
        "source": m,
        "one": {**m, "a": (7, (2, 3, 6))},
        "two": {**m, "b": (5, (3,))},
    }

    def all_maps(na, nb):
        for a, b in product(combinations(range(na), 3), combinations(range(nb), 1)):
            yield {**m, "a": (na, a), "b": (nb, b)}

    def signature(t):
        return frozenset(pairs(render(t, e)[1]))

    fixed = {signature(t) for t in all_maps(6, 4)}
    menu = {
        signature({**m, "a": v["a"], "b": w["b"]})
        for v, w in product(pool.values(), repeat=2)
    }
    broad = {signature(t) for t in all_maps(7, 5)}
    for n in all_maps(7, 5):
        for links in (e, [(("a", 1), ("b", 0), 0), (("a", 0), ("a", 2), 1)]):
            target = (n, links)
            truth = frozenset(pairs(render(n, links)[1]))
            bound = limits((m, e), target, pool)
            assert bound["degree"] and bound["slots"]
            assert [bound[k] for k in ("rank", "menu", "fixed")] == [
                truth in s for s in (broad, menu, fixed)
            ]
            if bound["rank"]:
                assert frozenset(pairs(forced((m, e), target)[1])) == truth
