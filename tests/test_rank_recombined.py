from collections import Counter

from experiments.structure import rank_recombined as r
from tests.test_recombine_contacts import brute, graphs


def test_self_contact():
    v = dict(r.options({"a", "b"}, Counter({("a", "a"): 3, ("a", "b"): 2})))
    assert v["a", 8] == ("a", (("a", 3), ("b", 2)))
    assert v["b", 2] == ("b", (("a", 2),))


def test_round_robin():
    originals = graphs()
    _, votes = r.model.fields(originals)
    stream = list(r.enumerate_balanced(originals, votes))
    assert len(stream) == len(brute(originals, True))
    assert len({tuple(obj["panels"]) for obj, _ in stream[:4]}) == 4
    for obj, score in stream:
        assert score == r.probability(obj, votes)
    trained = r.options(*r.x.unpack(originals[1]))
    result = r.predict(originals, ({d for d, s in trained}, {s for d, s in trained}))
    assert result["graphs"][result["first"]["star"]] == originals[1]
    assert all(len(v) == len(stream) - len(originals) for v in result["extra"].values())
