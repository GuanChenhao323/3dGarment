from experiments.structure import compile_allowances as cap


def graph(n=4, p="p", q="q", i=0):
    return {
        "meta": {"n_panels": 2, "n_stitches": 1},
        "panels": [
            {"name": s, "edges": [0] * t, "verts": [0] * t} for s, t in ((p, 3), (q, n))
        ],
        "stitches": [[[p, i], [q, 0], 1]],
    }


def test_names_and_origins():
    a, b = [
        next(cap.contexts(g, [p["name"] for p in g["panels"]]))
        for g in (graph(), graph(p="x", q="y", i=2))
    ]
    assert a[0][0] == b[0][0] and a[0][1] != b[0][1]
    assert a[0][0] != a[1][0]
    assert (
        next(cap.contexts(graph(3), ["p", "q"]))[0][0]
        == next(cap.contexts(graph(3), ["p", "q"]))[1][0]
    )


def test_support():
    assert cap.lower([0.1] * 19) == (19, 19, 0)
    assert cap.lower([0] + [0.1] * 19) == (20, 19, 0.1)
    assert cap.lower([0, 0] + [0.1] * 18) == (20, 18, 0)
    ambiguous = cap.observe({**graph(3), "relations": [["ease", 0, 0.2]]})
    assert len(ambiguous) == 3
    assert all(v == 0 for (t, _), v in ambiguous.items() if t == "anonymous")


def test_clip_and_preserve():
    g = graph()
    pred = [["ease", 0, 0.12]]
    bank = {
        k: cap.lower([v] * 20)
        for k, v in cap.observe({**g, "relations": [["ease", 0, 0.08]]}).items()
    }
    rules, _ = cap.build(g, ["x", "y"], {"mode": [0], "program": pred}, bank)
    assert rules["anonymous"] == [["ease", 0, 0.08]]
    assert rules["named"] == rules["mode"] == [0]
    assert rules["open"] == rules["direction"] == pred
    mode = [["gather", 1, 1.65]]
    rules, proof = cap.build(g, ["p", "q"], {"mode": mode, "program": pred}, bank)
    assert all(rules[t] == mode for t in cap.METHODS if t != "program")
    assert not proof
