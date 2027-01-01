import numpy as np
from propose_bundle_graphs import Search

from experiments.structure.count_challenge import choose, force, pool, proposals, split


def test_aggregate_gain_is_offset_by_masks_and_realization():
    masks = [(), (1, 0, 0), (1, 1, 0)]
    s = Search(
        [("a",), ("b",), ("a", "b")],
        [
            masks,
            masks,
            [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0)), ((0, 0, 1), (1, 1, 0))],
        ],
    )
    z = np.array([-4.0, 1, 0, -4, 1, 0, -9, 1, 0.8, 0.7])
    old = np.array([1, 4, 7])
    roster = {"a", "b"}
    assert list(proposals(s, z, old, roster)) == [(2, 2)]
    c, b = s.costs(z)
    ids, err = force(s, c, roster, 2, 2)
    assert not err and s.unpack(ids, c, b)["picks"] == [2, 2, 2]
    d = split(s, z, {"net": pool(s, z)}, old, ids, 2)
    assert (
        d["mask"] == -2
        and d["focal"] > 0
        and d["own"] < 0
        and np.isclose(d["fine"], -2.2)
    )
    assert force(s, c, roster, 2, 0)[1] == "infeasible"


def test_controls_and_abstention():
    def row(g, l, h):
        return {
            "failure": "",
            "values": {
                "net": g,
                "global": 0.5,
                "local": l,
                "shift": h,
                "focal": 3 - g,
                "fine": -g,
            },
        }

    z = [row(-1, 0, 0), row(2, 3, 1), row(1, 0, 0), row(0.9, 0, 2)]
    assert choose(z) == {"focal": 0, "net": 1, "agree": 2, "shift": 3}
    assert set(choose([]).values()) == {-1}
    assert set(choose(z + [{"failure": "limit"}]).values()) == {-2}
