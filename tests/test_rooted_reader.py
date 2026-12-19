import pytest
from fit_rooted_reader import Sewing, decide, fit


def panel(k, n):
    return {"name": k, "edges": [None] * n}


def example():
    return {
        "panels": [panel("A", 4), panel("B", 5), panel("C", 3)],
        "stitches": [
            [["A", 1], ["B", 0], 1],
            [["A", 3], ["C", 2], 0],
            [["C", 0], ["C", 1], 1],
        ],
        "relations": [["gather", 0, 1.25], ["ease", 1, 0.07], 0],
    }


def test_relabel_shift_reorder_swap_and_donor():
    g = example()
    h = {
        "panels": [panel("Z", 3), panel("X", 4), panel("Y", 5)],
        "stitches": [
            [["Z", 0], ["Z", 2], 1],
            [["Z", 1], ["X", 1], 0],
            [["Y", 3], ["X", 3], 1],
        ],
    }
    tables, _, n = fit([g])
    assert n == 3
    for a, b in zip(
        Sewing(g).signatures(), reversed(list(Sewing(h).signatures())), strict=True
    ):
        for (u, ia, ta), (v, ib, tb) in zip(a, b, strict=True):
            assert u == v and ta == tb and (ta or ia != ib)
    got = [decide(keys, tables)[0] for keys in Sewing(h).signatures()]
    assert got[2] == ["gather", 1, 1.25] and got[0] == 0
    assert got[1][:2] == ["ease", 0] and got[1][2] == pytest.approx(0.07)


def test_equivalent_sides_and_incompatible_neighbors():
    g = {
        "panels": [panel("a", 3), panel("b", 3)],
        "stitches": [[["a", 0], ["b", 0], 0]],
        "relations": [["ease", 1, 0.1]],
    }
    tables, ties, n = fit([g])
    assert (
        n == 1
        and ties == [1, 1, 1]
        and decide(next(Sewing(g).signatures()), tables) == (0, "default")
    )
    a = example()
    old = next(Sewing(a).signatures())
    a["stitches"][2][2] = 0
    new = next(Sewing(a).signatures())
    assert old[0] != new[0] and old[1:] == new[1:]
    a["stitches"].append(a["stitches"][0])
    with pytest.raises(ValueError):
        Sewing(a)
