from itertools import product

from experiments.structure import local_graph_support as mod


def example():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("b", "c"), ("a", "a")]
    mask = [[], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]]
    vocab = [mask, mask, mask, [[], [(0, 0, 0)]], [[], [(1, 0, 0)]], [[], [(0, 1, 0)]]]
    return keys, vocab


def render(keys, vocab, picks):
    return mod.vote.shape(
        mod.compile_actions(
            {k: v[j] for k, v, j in zip(keys, vocab, picks, strict=True)}
        )
    )


def test_exhaustive_tiny_domains():
    keys, vocab = example()
    rows = [
        [1, 1, 0, 1, 0, 0],
        [0, 2, 1, 0, 1, 0],
        [4, 2, 1, 0, 1, 0],
        [3, 4, 0, 0, 0, 1],
        [1, 3, 1, 1, 1, 0],
    ]
    targets = [render(keys, vocab, r) for r in rows]
    for source in ([0], [1, 3], [0, 1, 2, 3], [0, 1, 3, 4]):
        candidates = [rows[i] for i in source]
        possible = []
        for values in product(*(sorted(set(v)) for v in zip(*candidates, strict=True))):
            try:
                possible.append(render(keys, vocab, values))
            except ValueError:
                continue
        for target in targets:
            hit = any(mod.vote.compare(x, target)["incidence"] for x in possible)
            res = mod.search(keys, vocab, [{"picks": r} for r in candidates], target)
            assert res["status"] != "capped"
            assert (res["status"] == "found") == hit
            if hit:
                assert mod.vote.compare(render(keys, vocab, res["picks"]), target)[
                    "incidence"
                ]


def test_degree_histogram_is_insufficient_for_port_cover():
    keys, vocab = example()
    target = render(keys, vocab, [1, 3, 1, 1, 1, 0])
    plans = [
        {"picks": p}
        for p in ([1, 1, 0, 1, 0, 0], [0, 2, 1, 0, 1, 0], [3, 4, 0, 0, 0, 1])
    ]
    # A self stitch on A and the B-C link cover all ports but miss the chain.
    assert mod.search(keys, vocab, plans, target)["status"] == "graph"
    assert mod.search(keys, vocab, plans, target, cap=0)["status"] == "capped"
    assert mod.search(keys, vocab, plans[:2], target)["status"] == "histogram"

    # A parallel double join makes degree two available at positions 0 and 2.
    # The chain needs positions 0 and 1 simultaneously on B.
    vocab[0].append([1, 0, 1])  # The panel slots share a vocabulary.
    vocab[3].append([(0, 0, 0), (2, 2, 0)])
    plans[-1] = {"picks": [5, 5, 0, 2, 0, 0]}
    render(keys, vocab, plans[-1]["picks"])
    assert mod.search(keys, vocab, plans, target)["status"] == "ports"
