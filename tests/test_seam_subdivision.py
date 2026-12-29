import networkx as nx
import pytest

from experiments.structure.seam_subdivision import graph, merge_runs


def pair(n, offset, flip, ids):
    return {"p": n, "q": n}, [
        (("p", i), ("q", (offset + (-i if flip else i)) % n), flip) for i in ids
    ]


@pytest.mark.parametrize("f", [0, 1])
def test_wrapped_and_closed_runs(f):
    for ids, s in (([4, 0, 1], 3), ([1, 2, 3, 4, 0], 1)):
        plan = pair(5, 2, f, ids)
        sizes, st = merge_runs(plan)
        assert sizes == {"p": s, "q": s} and len(st) == 1 and st[0][2] == f
        assert merge_runs((sizes, st)) == (sizes, st)


def test_split_sign_gap_direction_self_and_isolates():
    for ids, n in (([0, 2], 2), ([0, 1], 1)):
        assert len(merge_runs(pair(5, 1, 0, ids))[1]) == n
    a, b = pair(5, 1, 0, [0, 1])
    b[1] = (("p", 1), ("q", 2), 1)
    assert len(merge_runs((a, b))[1]) == 2
    b[0] = (("p", 0), ("q", 1), 1)
    assert len(merge_runs((a, b))[1]) == 2
    b[1] = (("p", 1), ("q", 4), 1)
    assert len(merge_runs((a, b))[1]) == 2
    loop = ({"p": 4, "q": 1}, [(("p", 0), ("p", 3), 1), (("p", 1), ("p", 2), 1)])
    assert merge_runs(loop) == loop
    assert graph(loop, True).number_of_edges() == 1
    assert not nx.is_isomorphic(graph(loop, True), graph(({"p": 4}, loop[1]), True))
    with pytest.raises(ValueError):
        merge_runs((a, b + b))
