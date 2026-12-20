import numpy as np
import pytest

from experiments.structure.panel_library import (
    catalog,
    centered,
    distance,
    graft,
    masks,
    predict,
    select,
    shift,
)


def block(vertex, edge=0):
    return {
        "meta": {},
        "stitches": [[["a", edge], ["b", edge], 1]],
        "panels": [
            {"name": p, "verts": vertex, "edges": [0, 1, 2], "place": p} for p in "ab"
        ],
    }


V = [[0, 0], [0, 1], [2, 2]]


def test_roll_both_fields_and_keep_placement():
    ref = block(V)
    src = block(shift(V, 2), 1)
    b = catalog([(1, src)], set(masks(ref).values()))
    evidence, candidates = select(
        b, ref, predict(b, ref), {p["name"]: p for p in ref["panels"]}
    )
    assert evidence[0]["rank"] == 1 and evidence[0]["ids"][0] == (1, 0, 1)
    v = candidates["nearest"]["panels"][1]
    assert v["verts"] == V and v["edges"] == [1, 2, 0] and v["place"] == "b"
    assert shift((0, 1, 2), 2) == (2, 0, 1)


def test_query_does_not_consult_target_and_handles_ties():
    query = block(V)
    other = block((np.array(V) * 9).tolist())
    b = catalog(
        [(i, query) for i in range(1, 19)] + [(19, other)], set(masks(query).values())
    )
    fixed = predict(b, query)
    evidence, candidates = select(
        b, query, fixed, {p["name"]: p for p in other["panels"]}
    )
    assert (
        evidence[0]["rank"] == 0 and evidence[0]["chosen"]["reference_query"][0] == 19
    )
    assert candidates["nearest"] == candidates["restricted"] == query
    assert (
        candidates["reference_query"]["panels"][0]["verts"]
        == other["panels"][0]["verts"]
    )
    empty, out = select({}, query, predict({}, query), {})
    assert empty == [{"ids": []}, {"ids": []}] and all(z == query for z in out.values())


def test_no_scale_or_reflection_invariance():
    mat = centered(V)[None]
    assert distance(mat, np.array(V) + 10)[0] == pytest.approx(0)
    assert min(distance(mat, np.array(V) * 2)[0], distance(mat, V[::-1])[0]) > 0
    with pytest.raises(ValueError):
        graft(block(V)["panels"][0], ((0, 0, 0), {"edges": []}))
