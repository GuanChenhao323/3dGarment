from collections import Counter

from experiments.structure import grade_ranked_contacts as g
from tests.test_recombine_contacts import graphs


def test_graph_relabel():
    a = set("ab"), Counter({("a", "a"): 1, ("a", "b"): 2})
    graph = g.proof_graph(a, {"a": "z", "b": "x"})
    assert g.x.unpack(graph) == (set("zx"), Counter({("z", "z"): 1, ("x", "z"): 2}))


def test_combined_pool():
    sources = graphs()
    ranked = g.model.predict(sources, (set(), set()))
    old = {
        "original": sources,
        "free": {"first": None, "fresh": []},
        "fixed": {"first": None, "fresh": []},
    }
    groups = g.choices(ranked, old)
    for key in g.model.METHODS:
        assert groups[key + "_first"][0] in groups[key]
        assert groups[key][: len(sources)] == sources
