from collections import Counter
from itertools import product
from math import prod

from experiments.structure import recombine_contacts as m


def graphs():
    return [
        m.x.pack(set(names), Counter(v))
        for names, v in [
            ("ab", {("a", "b"): 1}),
            ("ab", {("a", "b"): 2}),
            ("abc", {("a", "a"): 2, ("b", "c"): 1}),
            ("ac", {("a", "c"): 1}),
            ("abcd", {("a", "a"): 2, ("a", "b"): 2, ("c", "d"): 1}),
        ]
    ]


def brute(src, restricted):
    panels, links = m.fields(src)
    results = {}
    for bits in product(*panels.values()):
        s = {k for k, (flag, _) in zip(panels, bits, strict=True) if flag}
        if restricted and not any(set(v["panels"]) == s for v in src):
            continue
        active = {k: v for k, v in links.items() if set(k) <= s}
        for choices in product(*active.values()):
            c = Counter({k: a for k, (a, _) in zip(active, choices, strict=True) if a})
            if c:
                results[m.compact(m.x.pack(s, c))] = prod(p for _, p in bits + choices)
    return results


def test_exact_priority():
    src = graphs()
    for restricted in (True, False):
        scores = brute(src, restricted)
        z = m.enumerate_plans(src, restricted, 1000)
        assert not z["truncated"] and scores[m.compact(z["first"])] == max(
            scores.values()
        )
        new = [m.compact(g) for g in z["fresh"]]
        assert set(new) == set(scores) - {m.compact(v) for v in src}
        assert [scores[t] for t in new] == sorted(
            (scores[t] for t in new), reverse=True
        )
        assert (
            m.enumerate_plans(src, restricted, len(src) + 2)["fresh"] == z["fresh"][:2]
        )
    assert m.enumerate_plans(src, False, limit=1)["truncated"]


def test_observe_only_together():
    p, v = m.fields(graphs())
    assert dict(p["d"])[1] == m.Fraction(1, 5)
    assert m.allowed(v, "d", "c") == {1}
    assert m.allowed(v, "a", "d") == {0}
    assert m.allowed(v, "b", "a") == {0, 1, 2}
    assert m.allowed(v, "a", "a") == {0, 2}
