import pytest
from generate_connected_donors import block, join, make_reader, partitions, propose
from stitch_topology import contour_key


def chain(n=3, m=3):
    return (
        {"a": n, "b": 4, "c": 4, "d": m},
        [(("a", 0), ("b", 1), 1), (("c", 0), ("b", 2), 0), (("c", 2), ("d", 0), 1)],
        [0, ["gather", 0, 1.1], 0],
    )


def test_cuts():
    z = chain()
    assert list(partitions(*z[:2])) == [(("a", "b"), ("c", "d"))]
    z[1].append((("d", 1), ("a", 1), 1))
    assert len(list(partitions(*z[:2]))) == 2
    z[0]["e"] = 4
    assert not list(partitions(*z[:2]))


def test_donor():
    x, y = chain(4, 5), chain(6, 7)
    a, b = block(x, "ab"), block(y, "cd")
    plan, d = join(a, b)
    assert d == 0 and plan[2][-1] == ["gather", 1, 1.1]
    assert contour_key(*plan[:2]) == contour_key(*chain(4, 7)[:2])
    y[2][1] = ["gather", 1, 1.1]
    assert join(a, block(y, "cd"))[1] == 1
    with pytest.raises(ValueError):
        join(a, a)


def test_parallel():
    x = chain()
    x[1].append((("b", 3), ("c", 1), 0))
    x[2].append(0)
    plan, d = join(block(x, "ab"), block(x, "cd"))
    assert d == 0 and contour_key(*plan[:2]) == contour_key(*x[:2])


def test_selection():
    pool = [chain(4, 5), chain(6, 7), chain(8, 9)]
    pool[1][2][1] = 0
    x = propose(pool, make_reader(pool), [0, 1, 2])
    assert "rank" not in x
    assert x["distance"][0][-1] == 1 and x["compatible"][0][-1] == 0
    assert len(x["distance"]) == 6
