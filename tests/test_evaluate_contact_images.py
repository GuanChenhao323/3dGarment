from collections import Counter

from experiments.structure.evaluate_contact_images import assess, core


def test_self_edges_and_parallel_counts():
    a = set("abc"), Counter({("a", "a"): 1, ("a", "b"): 2})
    b = set("xyz"), Counter({("y", "y"): 1, ("x", "y"): 2})
    r = assess(a, b, b)
    assert r["graph"] == 1 and r["named"] == 0
    b[1]["y", "y"] = 2
    b[1]["x", "y"] = 1
    assert assess(a, b, b)["repeat_error"] == 1
    b[1].clear()
    b[1]["x", "z"] = 3
    assert assess(a, b, b)["partner_error"] == 1
    b[0].add("w")
    assert assess(a, b, b)["panel_error"] == 1


def test_named_induced_graph():
    a = set("abc"), Counter({("a", "a"): 1, ("a", "b"): 2})
    b = set("acd"), Counter({("a", "a"): 1, ("c", "d"): 4})
    assert core(a, b)
    b[1]["a", "a"] = 2
    assert not core(a, b)
