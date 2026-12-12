import pytest

pytest.importorskip("torch")
from audit_vertex_topology import cluster


def test_subdivision_variants_do_not_count_as_independent_wins():
    rows = [
        {"exact": i, "collapsed": 0, "m": {"a": {"verified": 1}, "b": {"verified": 0}}}
        for i in range(8)
    ]
    results = [
        cluster(rows, k, "m", "a", "m", "b", "verified") for k in ("exact", "collapsed")
    ]
    assert [r["clusters"] for r in results] == [8, 1]
    assert [r["drop_max_gain"] for r in results] == [7, 0]
    assert results[1]["p_ppm"] == 1000000 and results[0]["p_ppm"] < 10000
    rows[0]["m"]["b"]["verified"] = 2
    with pytest.raises(ValueError):
        cluster(rows, "exact", "m", "a", "m", "b", "verified")
