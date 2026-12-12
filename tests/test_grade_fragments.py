import pytest

pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, name
from edge_program import meta
from grade_fragments import grade, graph, sizes, summarize


def fixture():
    t = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    names = [name(0), name(1)]
    stitches = [[[names[0], 0], [names[1], 0], 0]]
    g = {
        "meta": meta(names, stitches),
        "panels": [
            {"name": k, "edges": [["line"]] * 3, "verts": [[0, 0], [10, 0], [0, 10]]}
            for k in names
        ],
        "stitches": stitches,
    }
    r = {
        "ids": [0],
        "mean": 0,
        "sum": 0,
        "draw": {"rank": 1, "status": "ok", "geometry": g},
        "rules": {"rank": 1, "status": "ok"},
    }
    obj = {
        "rank": 1,
        "paths": [t],
        "sources": [[1]],
        "sums": [-3.0],
        "whole": r,
        "mixed": r,
    }
    return t, g, obj


def test_check_graph():
    t, g, obj = fixture()
    assert sizes(bytes(t)) == [3, 3]
    keys = {graph(bytes(t))}
    row = grade(obj, g, keys, 1)
    assert row["whole"]["exact"] == row["mixed"]["any_graph"] == 1
    assert summarize([row])[1]["exact_gains"] == 0
    obj["paths"][0][0] += 1
    with pytest.raises(ValueError):
        grade(obj, g, keys, 1)


def test_failures_preserve_pool_coverage():
    t, g, obj = fixture()
    obj["mixed"]["draw"]["status"] = obj["mixed"]["rules"]["status"] = (
        "generation_rejected"
    )
    rec = grade(obj, g, {graph(bytes(t))}, 1)
    assert rec["mixed"]["exact"] == 0 and rec["mixed"]["any_graph"] == 1
