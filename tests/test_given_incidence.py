import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from given_incidence import strip


def test_graph_unchanged_by_contours_and_rules():
    g = {
        "meta": {},
        "panels": [
            {"name": "a", "verts": [[0, 0], [10, 0], [0, 10]], "edges": [["line"]] * 3}
        ],
        "stitches": [[["a", 1], ["a", 0], 1]],
    }
    other = deepcopy(g)
    other["panels"][0].update(
        verts=[[9, 99], [100, 25], [100, 6]],
        edges=[["arc", 10], ["line"], ["quad", [10, 9]]],
        place=[20] * 6,
    )
    other["relations"] = [["gather", 1, 1.25]]
    assert (
        strip(g)
        == strip(other)
        == {"sizes": {"a": 3}, "stitches": g["stitches"], "status": "ok"}
    )


def test_standardize_without_extrapolating():
    from summarize_given_incidence import overlap

    rows = [
        {"n_gt": n, "unseen": u, "ok": v}
        for n, u, v in [
            (2, 0, 1),
            (2, 0, 0),
            (2, 1, 1),
            (3, 1, 0),
            (3, 1, 1),
            (3, 0, 1),
            (5, 1, 0),
            (10, 0, 0),
        ]
    ]
    a, b = overlap(rows)
    assert a["n"] == b["n"] == 3 and a["strata"] == 2
    assert a["ok_ppm"] == 833333 and b["ok_ppm"] == 666667
