from copy import deepcopy

from fit_rooted_reader import Sewing, decide, fit
from fit_stitch_address_table import swap

from experiments.structure.paired_walk import (
    METHODS,
    Walk,
    predict,
    select,
    shell,
    train,
)


def make():
    return {
        "panels": [
            {"name": p, "edges": [None] * n}
            for p, n in zip("abc", [7, 5, 3], strict=True)
        ],
        "stitches": [
            [["a", 0], ["b", 1], 0],
            [["b", 0], ["a", 4], 1],
            [["a", 2], ["c", 2], 1],
            [["a", 5], ["a", 6], 1],
            [["b", 3], ["c", 0], 0],
        ],
        "relations": [["gather", 0, 1.4], 0, ["ease", 1, 0.08], 0, 0],
    }


def test_cyclic_transport():
    g = make()
    names = {"a": "x", "b": "z", "c": "y"}
    lens = {p["name"]: len(p["edges"]) for p in g["panels"]}

    def change(v):
        p, i = v
        return [names[p], (i + lens[p] // 2) % lens[p]]

    h = {
        "panels": [{"name": names[k], "edges": [None] * lens[k]} for k in "cab"],
        "stitches": [[change(b), change(a), f] for a, b, f in reversed(g["stitches"])],
    }
    bank, groups, n = train([g])
    assert n == 5
    a, b = [predict(shell(x), bank, groups) for x in (g, h)]
    assert a["group"] == b["group"]
    for name in set(METHODS) - {"named"}:
        for x, y in zip(
            a["policies"][name], reversed(b["policies"][name]), strict=True
        ):
            assert x[1] == y[1]
            assert y[0] == (0 if not x[0] else [x[0][0], 1 - x[0][1], x[0][2]])
    ref = fit([g])[0]
    assert [decide(ks, ref)[0] for ks in Sewing(g).signatures()] == [
        x[0] for x in a["policies"]["rooted"]
    ]


def test_split_and_mirror():
    g = make()
    h = deepcopy(g)
    h["panels"][2]["edges"].append(None)
    # Inserting inside the free interval shifts the next sewn endpoint.
    h["stitches"][2][1][1] = 3

    def keys(obj, m):
        return [q[m][0] for q in Walk(obj).queries()]

    assert keys(g, "gap") == keys(h, "gap")
    assert keys(g, "count") != keys(h, "count")
    assert keys(g, "bare") == keys(h, "bare")
    assert Walk(g).group == Walk(h).group
    for a, b, _ in h["stitches"]:
        for u in (a, b):
            if u[0] == "a":
                u[1] = 6 - u[1]
    assert keys(g, "bare") != keys(h, "bare")


def test_tied_root_and_missing_prefix():
    assert select([(0, "q", 0, True)], {}, "gap") == [0, -2, 0, 0]
    assert select([(0, "q", 0, False)], {}, "gap") == [0, -1, 0, 0]
    levels = [(0, "a", 0, False), (8, "b", 1, False), (4, "c", 0, False)]
    t = {(8, "b"): ([3, 1.25], 8), (4, "c"): ([0, 0], 3)}
    assert select(levels, t, "gap") == [["gather", 1, 1.25], 8, 1 << swap(3), 19]
    assert select(levels, t, "ends") == [0, 4, 3, 3]
