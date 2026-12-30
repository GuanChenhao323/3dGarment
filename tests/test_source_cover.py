import itertools
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from propose_bundle_graphs import Search

    from experiments.structure import source_cover

    return source_cover, Search


def test_need_two_sources(api):
    c, Search = api
    keys = [(k,) for k in "abc"] + [(k, k) for k in "abc"]
    s = Search(keys, [[(), (1, 1, 0)]] * 3 + [[(), ((0, 1, 0),)]] * 3)
    a = s.offsets[:-1]
    host = a + [1, 0, 0, 1, 0, 0]
    donors = a + np.array([[1, 1, 0, 1, 1, 0], [1, 0, 1, 1, 0, 1]])
    t = ({k: 3 for k in "xyz"}, [((k, 0), (k, 1), 0) for k in "xyz"])
    for level in c.STAGES:
        v = c.solve(s, host, donors, t, level)
        assert v["sources"] == [0, 1] and v["picks"] == [1] * 6
        assert c.solve(s, host, donors[:1], t, level)["status"] == "infeasible"
    # One longer ring changes only exact matching.
    t[0]["x"] = 4
    assert c.solve(s, host, donors, t, "oriented")["sources"] == [0, 1]
    assert c.solve(s, host, donors, t, "exact")["status"] == "infeasible"


def test_compare_enumeration(api):
    c, Search = api
    s = Search(
        [("a",), ("b",), ("a", "b")],
        [
            [(), (1, 1, 0), (0, 1, 0, 1)],
            [(), (1, 1, 0), (0, 1, 0, 1)],
            [
                (),
                ((0, 0, 0), (1, 1, 1)),
                ((1, 1, 1), (3, 3, 1)),
                ((0, 1, 0), (1, 3, 0)),
            ],
        ],
    )
    src = s.offsets[:-1] + np.array([[1, 1, 1], [2, 2, 2], [1, 2, 3]])
    for flips in itertools.product((0, 1), repeat=2):
        for a, b in ((3, 3), (4, 4), (3, 4)):
            target = (
                {"q": b, "x": a},
                [
                    (("q", b - 1), ("x", a - 1), flips[0]),
                    (("q", 1), ("x", 1), flips[1]),
                ],
            )
            truth = {}
            for ids in itertools.product(*(set(col) for col in src.T)):
                if np.any(
                    np.asarray(s.A[:, list(ids)].sum(axis=1)).reshape(-1) < s.lo
                ) or np.any(
                    np.asarray(s.A[:, list(ids)].sum(axis=1)).reshape(-1) > s.hi
                ):
                    continue
                zero = np.zeros_like(s.ind)
                data = c.shape(s.unpack(np.array(ids), zero, zero)["actions"])
                n = 0 if np.array_equal(ids, src[0]) else 1
                for k, v in c.match(data, target).items():
                    if v:
                        truth[k] = min(n, truth.get(k, n))
            for k in c.STAGES:
                w = c.solve(s, src[0], src[1:], target, k)
                if k not in truth:
                    assert w["status"] == "infeasible"
                else:
                    assert len(w["sources"]) == truth[k]
