from collections import Counter

from experiments.structure.decode_spatial_contacts import (
    candidate_pool,
    graphs,
    skeleton,
    solve,
    x,
)


def test_order_free_skeleton():
    c = Counter({("a", "b"): 3, ("b", "b"): 1})
    p = x.pack({"a", "b", "c"}, c)
    graph = skeleton(p)
    assert graph[0] == {"a": 3, "b": 5, "c": 3}
    assert x.sizes(graph) == x.unpack(p)
    assert len({end for u, v, _ in graph[1] for end in (u, v)}) == 8
    assert solve(x.pack({"a"}, {}), None, None, None, None, None) == {
        "failure": "empty"
    }


def test_oracle_selection():
    row = {
        "graphs": {m: {"local": 1, "shift": 2, "global": 3} for m in graphs.model.ARMS}
    }
    g = {
        "novel": True,
        "data": {
            m: {
                "scores": {
                    "local": {"graph": 1},
                    "shift": {"graph": 1},
                    "global": {"graph": 0},
                }
            }
            for m in graphs.model.ARMS
        },
    }
    assert candidate_pool(row, g) == [1]
    g["novel"] = False
    assert not candidate_pool(row, g)
