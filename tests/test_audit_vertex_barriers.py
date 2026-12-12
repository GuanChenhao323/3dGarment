import pytest

pytest.importorskip("torch")
from audit_vertex_barriers import breakdown, offsets, summarize


def test_counts_check_orientation():
    a, b = ["a", 0], ["b", 0]
    op = ["gather", a, b, 2]
    c = breakdown([op], [["gather", b, a, 2]], {0}, lambda _: True)
    assert c["gather"] == c["type_hit"] == c["arc"] == 1 and not c["ordered_code_hit"]
    with pytest.raises(ValueError):
        breakdown([op], [["gather", ["c", 0], a, 2]], {0}, lambda _: False)


def test_centroid_and_tails():
    g = {"panels": [{"verts": [[0, 0], [0, 1], [1, 1]]}]}
    q = {"panels": [{"verts": [[5, 5], [-5, -4], [1, 1]]}]}
    m, s = offsets(g, q)
    assert s == 0 and list(m) == [10, 10, 0]
    r = summarize(
        "fit",
        [{"fit": {"moves": m, "shift": s, "counts": {}}}, {"fit": None}],
        "total",
        "bounded",
    )
    assert (
        r["valid"] == 1
        and r["n"] == 2
        and r["p100_um"] == 10000
        and not r["designs_over_10"]
    )
