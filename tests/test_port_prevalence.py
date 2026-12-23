import numpy as np
import pytest

from experiments.structure import port_prevalence as z


def test_graph_similarity_average():
    # A single isolated node, two isolated nodes, and a loop.
    loop = ((0, "a", 1, 0, 0), (0, "a", -1, 0, 0))
    raw = {("a", ()): [0, 1], ("b", ()): [1], ("a", loop): [2]}
    table = z.src.fit(raw, np.ones((1, 3)) / 3)
    for d in ({"a": ()}, {"a": (), "b": ()}, {"a": loop}):
        g = z.src.graph(d)
        truth = 0
        for h in ({"a": ()}, {"a": (), "b": ()}, {"a": loop}):
            other = z.src.graph(h)
            truth += (
                len(set(z.src.tokens(g)) & set(z.src.tokens(other)))
                / (2 * np.sqrt(len(g) * len(h)))
                / 3
            )
        assert z.src.evaluate(g, *table, 0)["neighborhood"] / 1e9 == pytest.approx(
            truth, abs=1e-9
        )


def test_prefer_old_only_after_both_ties():
    v = [{"score": k, "scores": {"prior": j}} for j, k in [(2, 4), (2, 4), (1, 5)]]
    assert z.pick(v, 1, "prior") == 1
    assert z.pick(v, 2, "prior") == 0
