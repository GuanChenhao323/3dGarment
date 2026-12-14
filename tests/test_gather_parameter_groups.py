import sys
from itertools import combinations
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gather_parameter_groups import assess, band, feasible, grid, grouping, minimum


def test_closed():
    assert minimum([(1, 3), (3, 4), (2, 6)])["values"] == ["3"]
    assert minimum(grid([band(1.235, 1500)])) is None
    assert minimum(grid([band(1.23, 1500)]))["values"] == ["123"]
    assert minimum([]) == {"indices": [], "values": []}


def test_minimum():
    rng = Random(110)
    for _ in range(60):
        v = [sorted(rng.sample(range(12), 2)) for _ in range(6)]
        expected = min(
            k
            for k in range(1, 7)
            if any(
                all(any(a <= x <= b for x in z) for a, b in v)
                for z in combinations(range(12), k)
            )
        )
        assert len(minimum(v)["indices"]) == expected


def test_groups():
    e = [("a", "x"), ("a", "y"), ("b", "y"), ("x", "c")]
    a = grouping(e, "bipartite")
    assert a[0] == a[1] == a[2] != a[3]
    assert len(set(grouping(e, "connected"))) == 1
    assert feasible(a, [(3, 5), (3, 4), (2, 3), (6, 7)])
    s = assess([(u, w, 1.5 if u != "x" else 2.1, 250) for u, w in e], 1)
    assert s["methods"]["connected"]["possible"] == 0
    assert s["methods"]["bipartite"]["possible"] == 1
    assert s["methods"]["bipartite"]["permuted"] < 128
