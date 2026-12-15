from itertools import product

import numpy as np
from boundary_bundles import compile_actions
from propose_bundle_graphs import WIDTH, Search


def test_classes_match_exact_enumeration():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (1, 0, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(), (1, 0, 0), (1, 0, 0, 0), (1, 1, 0)],
        [(), ((0, 1, 0),), ((1, 2, 1),)],
        [(), ((0, 0, 0),), ((0, 0, 1),), ((0, 0, 1), (1, 1, 0))],
    ]
    d = Search(keys, vocab)
    rng = np.random.default_rng(582)
    for scale in (0.1, 1, 20, 100):
        z = rng.normal(size=len(d.ind)) * scale
        candidates = []
        for picks in product(*(range(len(v)) for v in vocab)):
            sel = {k: v[i] for k, v, i in zip(keys, vocab, picks, strict=True)}
            try:
                compile_actions(sel)
            except ValueError:
                continue
            graph = tuple(
                int(bool(v)) if len(k) == 1 else len(v) for k, v in sel.items()
            )
            candidates.append((-z[d.offsets[:-1] + picks].sum(), graph, picks))
        candidates.sort()
        plans = d.propose(z, d.decode(z)["joint"])
        for k, r in plans.items():
            unique = {}
            for _, graph, ids in candidates:
                unique.setdefault(graph if k == "graphs" else ids, ids)
            assert [tuple(x["picks"]) for x in r["candidates"]] == list(
                unique.values()
            )[:WIDTH]
            assert r["stop"] == ("width" if len(unique) >= WIDTH else "exhausted")
            assert r["candidates"][r["choice"]]["broad"] == min(
                x["broad"] for x in r["candidates"]
            )


def test_presence_probability():
    d = Search(
        [("a",), ("a", "a")], [[(), (1, 1, 0), (1, 1, 0, 0)], [(), ((0, 1, 0),)]]
    )
    fine, broad = d.costs([0, -0.2, -0.2, 0, 0])
    assert np.isclose(broad[0], np.log(2) - 0.2)
    assert fine[0] == broad[1] == broad[2] == 0
