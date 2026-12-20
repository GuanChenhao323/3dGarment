import random

from find_minimum_panel_ports import build, cover, find_source, width
from fragment_cover import Layout, graph, partition

from tests.test_fragment_cover import example


def test_exact_width_against_enumeration():
    rng = random.Random(98)
    for n in range(2, 8):
        for _ in range(5):
            links = [(i, i + 1) for i in range(n - 1)] + [
                (rng.randrange(n), rng.randrange(n)) for _ in range(6)
            ]
            sizes, seams = example(n, links)
            t = Layout(graph((sizes, seams), ops=[0] * len(links)))
            bank = []
            for _ in range(4):
                boundary = {}
                contacts = []
                for a, b, f in seams:
                    if a[0] == b[0] or rng.randrange(3):
                        contacts.append((a, b, f))
                    else:
                        for p in (a, b):
                            j = n + len(boundary)
                            boundary[j] = 12
                            contacts.append((p, (j, 0), f))
                bank.append(
                    Layout(graph((sizes | boundary, contacts), ops=[0] * len(contacts)))
                )
            find = find_source(t, bank, build(bank), None)
            for k in range(7):
                possible = {b.code(m, True)[0] for b in bank for m in b.fragments(k)}
                items = {m for m in t.fragments(k) if t.code(m, True)[0] in possible}
                pred = cover(t, find, k)
                assert (pred is None) == (partition((1 << n) - 1, items) is None)
                if pred:
                    assert set(pred) <= items
                    assert max(width(t, m) for m in pred) <= k
