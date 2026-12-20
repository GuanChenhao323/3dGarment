from itertools import permutations, product

import networkx as nx

from experiments.structure import merge_stars as core
from experiments.structure.star_assignment import evaluate, graph, hall


def test_hall_deficit_vs_exhaustion():
    target = [None, 0, 2, 2]
    for d in product(({None, 0}, {2}, {0, 2}), repeat=4):
        z = hall(d, target)
        assert z["miss"] == min(
            sum(k not in m for k, m in zip(seq, d, strict=True))
            for seq in permutations(target)
        )
        assert z["available"] == [
            j for j, k in enumerate(target) if any(k in d[i] for i in z["slots"])
        ]
        assert len(z["slots"]) - len(z["available"]) == z["miss"]


def chain(n, m, flip):
    return core.extract(
        (
            {"a": n + 1, "b": n + m, "c": m + 1},
            [(("a", i), ("b", i), 0) for i in range(n)]
            + [(("b", n + i), ("c", i), flip) for i in range(m)],
        )
    )


def test_crossing_requires_mutual_direction():
    def sides(i, j, f):
        return core.extract(
            (
                {"a": 3, "b": 3, "c": 3, "d": 3},
                [(("b", 0), ("c", 0), f)]
                + [(("a", k), ("b", 1 + k), 0) for k in range(i)]
                + [(("c", 1 + k), ("d", k), 0) for k in range(j)],
            )
        )

    sources = {"x": sides(1, 1, 0), "y": sides(2, 2, 1)}
    r = evaluate(sources, sides(1, 2, 1))["counts"]
    assert r["loose"] and not r["strict"]


def test_strict_vs_all_assignments():
    pool = {"x": chain(1, 2, 1), "y": chain(1, 1, 0), "z": chain(2, 2, 1)}
    picks, _ = core.enumerate_choices(pool)
    for i, j, f in product((1, 2, 3), (1, 2, 3), (0, 1)):
        g = chain(i, j, f)
        r = evaluate(pool, g)
        assert r["counts"]["strict"] == any(
            nx.is_isomorphic(graph(g), core.multigraph(core.restore(pool, p)))
            for p in picks
        )
    assert (
        evaluate(pool, {**pool["x"], "e": core.Star(3, (), ())})["certificates"][
            "presence"
        ]["miss"]
        == 1
    )
