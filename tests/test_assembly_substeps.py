import numpy as np
import pytest

from experiments.assembly.trace_substeps import classify, remote, tables

STAGES = ["start", "integrate", "sew", "vt", "vv"]
A = (1, 2)
B = (3, 5)


def test_resolved_then_reappearing():
    v = classify(STAGES, [set(), {A}, {A, B}, {B}, {A, B}])
    assert v["onset"] == [[1, 2, "vv"], [3, 5, "sew"]]
    assert v["vote"] == "mixed"
    assert v["resolved"] == 0
    v = classify(STAGES, [set(), {A}, {A}, {B}, {B}])
    assert v["vote"] == "during"
    assert v["resolved"] == 1
    assert v["onset"] == [[3, 5, "vt"]]
    with pytest.raises(ValueError, match="transition"):
        classify(STAGES, [{A}, {A}, {A}, set(), {A}])


def test_vote_by_design_ignores_number_of_pairs():
    def item(early):
        v = classify(
            STAGES,
            [set(), {A}, {A}, {A}, {A}]
            if early
            else [set(), set(), set(), {A}, {A, B}],
        )
        return {**v, "first_frame": 2, "frame": 1}

    d = tables([{"both": item(i < 4), "sew": item(False)} for i in range(6)])
    p, c = d["subtrace_counts.csv"]
    assert p["inspect_survivors"] == 1 and p["same_vote"] == 2
    assert p["terminal"] == 8 and p["before"] == 4
    assert c["inspect_corrections"] == 1 and c["terminal"] == 12


def test_face_test_excludes_virtual_adjacency():
    x = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [2, 2, 1]]
    )
    f = np.arange(6).reshape(2, 3)
    assert remote(x, f, np.arange(6)) == {(0, 1)}
    assert not remote(x, f, np.array([0, 1, 2, 0, 4, 5]))
