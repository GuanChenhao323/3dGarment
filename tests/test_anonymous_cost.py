from itertools import product

import networkx as nx
import numpy as np
import pytest

from experiments.structure import anonymous_cost as bound
from experiments.structure.full_menu_draw import dec


def tiny():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("b", "c"), ("a", "a")]
    m = [(), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 0, 0)]
    vocab = [m, m, m, [(), ((0, 0, 0),)], [(), ((1, 0, 0),)], [(), ((0, 1, 0),)]]
    return dec.Search(keys, vocab)


def exact(s, picks):
    return s.unpack(s.offsets[:-1] + np.array(picks), s.ind, s.ind)["actions"]


@pytest.mark.parametrize(
    ("degrees", "edge_counts", "edges"),
    [
        ([1, 1, 2], [1, 1], [("u", "v"), ("v", "w")]),
        ([0, 2], [1], [("u", "u")]),
        ([2, 2], [2], [("u", "v"), ("u", "v")]),
    ],
)
def test_histogram_against_all_independent_slot_choices(degrees, edge_counts, edges):
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("b", "c"), ("a", "a")]
    masks = [(), (0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1)]
    options = [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))]
    s = dec.Search(keys, [masks] * 3 + [options, options[:2], [(), ((0, 1, 0),)]])
    graph = nx.MultiGraph()
    graph.add_nodes_from("uvw"[: len(degrees)])
    graph.add_edges_from(edges)
    costs = np.random.default_rng(212).random(len(s.ind))
    rows = bound.cheap_options(s, costs)
    result = bound.histogram(s, rows, costs, graph)
    minima = []
    for start, want, count in ((0, degrees, sum), (3, edge_counts, len)):
        candidates = []
        for ix in product(*(range(len(v)) for v in s.vocab[start : start + 3])):
            choices = [s.vocab[start + j][k] for j, k in enumerate(ix)]
            if sorted(count(x) for x in choices if x) == want:
                candidates.append(
                    sum(costs[s.offsets[start + j] + k] for j, k in enumerate(ix))
                )
        minima.append(min(candidates))
    assert result == pytest.approx(minima)


def test_anonymous_flow_costs_against_enumeration():
    s = tiny()
    target = bound.flow.shape(exact(s, [1, 3, 1, 1, 1, 0]))
    graph = bound.incidence(target)
    c = np.random.default_rng(339).uniform(size=(3, len(s.ind)))
    full = []
    relaxed = []
    incumbent = []
    for v in product(*[range(len(a)) for a in s.vocab]):
        ids = s.offsets[:-1] + np.array(v)
        try:
            g = bound.assigned_graph(s, ids)
        except ValueError:
            continue
        match = nx.is_isomorphic(g, graph)
        if match:
            relaxed.append(ids)
        try:
            exact(s, v)
        except ValueError:
            continue
        incumbent.append((ids, match))
        if match:
            full.append(ids)
    for cost in c:

        def score(ix, cost=cost):
            return cost[ix].sum()

        ids, hit = min(incumbent, key=lambda pair: score(pair[0]))
        out = bound.compare_cost(s, target, cost, score(ids), hit)
        assert out["g"]["cost"] == pytest.approx(min(map(score, relaxed)))
        assert out["f"]["cost"] == pytest.approx(min(map(score, full)))
        assert sum(out["h"]) <= out["g"]["cost"] + bound.EPS


def test_self_loop_and_isolated_panel():
    s = tiny()
    v = [3, 0, 5, 0, 0, 1]
    target = bound.flow.shape(exact(s, v))
    cost = np.ones(len(s.ind))
    cost[s.offsets[:-1] + np.array(v)] = 0
    out = bound.compare_cost(s, target, cost, 0, True)
    assert out["reason"] == "correct" and out["f"]["picks"] == v
    assert out["g"]["cost"] == out["f"]["cost"] == 0


def test_first_exclusion_and_uncertainty():
    def check(h, g, f):
        return bound.classify(
            h,
            {"status": "optimal", "cost": g},
            {"status": "optimal", "cost": f},
            1,
            False,
        )

    assert check(2, 3, 4) == "counts"
    assert check(0.5, 2, 4) == "partners"
    assert check(0.5, 0.7, 2) == "ports"
    assert check(0.5, 0.7, 1) == "tied"
    assert (
        bound.classify(
            1, {"status": "unknown"}, {"status": "optimal", "cost": 1}, 1, False
        )
        == "unknown"
    )
    with pytest.raises(ValueError, match="Nonmonotone"):
        check(3, 2, 1)
