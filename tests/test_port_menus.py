from itertools import product

import numpy as np

from experiments.structure import port_menus as m


def test_forbid_exact_graph():
    names = [("a", ("b",)), ("a", ("b",)), ("a", ()), ("b", ("a",)), ("c", ("c", "c"))]
    graph = {"a": ("b",), "b": ("a",)}
    cut = m.reject(names, graph)
    for z in product([0, 1], repeat=len(names)):
        if sum(z[:3]) > 1:
            continue
        chosen = dict(names[i] for i in np.flatnonzero(z))
        assert bool((cut.A @ z > cut.ub).item()) == (graph == chosen)


def test_graph_not_shape():
    v = (("line", "a", 1, 0, 3), ("arc", "a", -1, 0, 3), ("line", "", 0, 0, 0))
    assert m.signature(v) == m.signature(m.model.untyped(v[::-1])) == ("a", "a")
