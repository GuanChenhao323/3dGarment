import numpy as np
from tied_bundles import cliques, common, optimum, relations, shared


def test_no_transitive_edges_or_inconsistent_state_cycles():
    links = [[1, 2, 80, [[0, 1, 40], [1, 0, 40]]], [2, 3, 70, [[0, 0, 35], [1, 1, 35]]]]
    d = {(h, i): ("gather", 1.1, 2.0, 1.5) for h in range(1, 4) for i in range(2)}
    assert cliques([1, 2, 3], links, relations(links), d) == [(1, 2)]
    links.append([1, 3, 60, [[0, 0, 30], [1, 1, 30]]])
    assert common((1, 2, 3), relations(links), d) == []
    links[-1][-1] = [[0, 1, 30], [1, 0, 30]]
    assert cliques([1, 2, 3], links, relations(links), d) == [(1, 2, 3)]


def test_tied_value_intersects_ranges_and_selects_joint_state():
    def item(a, b, w):
        return w, (a + b) / 2, np.array([a]), np.array([b]), np.full((3, 1), w)

    group = (1, 2)
    cache = {
        1: [item(1.2, 1.3, 0.51), item(1.5, 1.7, 0.49)],
        2: [item(1.35, 1.45, 0.51), item(1.6, 1.8, 0.49)],
    }
    states = [((0, 0), 1.1, 2.0), ((1, 1), 1.2, 1.65)]
    d = {(h, j): ("gather", 1.1, 2.0, 1.5) for h in group for j in range(2)}
    weight, pos = shared(group, states[1], cache, d)
    np.testing.assert_allclose(weight, 0.98)
    np.testing.assert_allclose(pos, 1.625)
    choices = optimum(group, states, cache, d)
    assert choices["tied"] == [[1, 1.625], [1, 1.625]]
    assert choices["state"] == choices["independent"]
    assert choices["amount"][0] == choices["amount"][1]
