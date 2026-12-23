from collections import defaultdict
from itertools import product

import numpy as np
import pytest

from experiments.structure import predict_split_assembly as s


def edge(q="", n=0, f=0):
    return ("L", q, n, f, 0)


def test_star_ignores_placement_but_not_absence():
    loop = (edge("a", 1), edge("a", -1))
    free = (edge(),)
    raw = {("a", loop): [0], ("a", (*loop, edge())): [1], ("a", free): [2]}
    w = np.array([[0.2, 0.4, 0.1, 0.3]])
    np.testing.assert_allclose(s.fit(raw, w, list(raw)), [[0.3, 0.3, -0.2]])
    with pytest.raises(ValueError, match="Duplicate panel"):
        s.fit({**raw, ("a", free): [0]}, w, list(raw))


def test_mandatory_negative_states_match_product():
    opts = [
        (p, (edge(q, 1, f),) + (edge(),) * n)
        for p, q in (("a", "b"), ("b", "a"))
        for f in (0, 1)
        for n in (1, 2)
    ]
    opts += [("c", (edge(),)), ("a", (edge("b", 1, 2),))]
    groups = defaultdict(list)
    for j, (p, v) in enumerate(opts):
        groups[p, s.signature(v)].append(j)
    g = s.name(opts, [0, 4, 8])
    x = -np.array([1.0, 2, 4, 8, 16, 32, 64, 128, 256, 0])
    out = s.fixed(opts, groups, g, x)
    expected = sorted(
        [
            (int(sum(x[[i, j, 8]]) * 10**9), [i, j, 8])
            for i, j in product(range(4), range(4, 8))
            if i // 2 == (j - 4) // 2
        ],
        reverse=True,
    )
    assert [(r["score"], r["ids"]) for r in out["rows"]] == expected[:4]
    assert not out["limit"]
    anchor = {"score": 0, "ids": [3, 7, 8]}
    tied = s.fixed(opts, groups, g, x * 0, anchor)
    assert tied["rows"][0] == anchor and len(tied["rows"]) == 4
    with pytest.raises(ValueError, match="Inconsistent"):
        s.fixed(opts, groups, g, x, anchor)
