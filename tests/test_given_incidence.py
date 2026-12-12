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


def test_similarity_lengths_and_arc_mobility():
    import numpy as np
    import pytest
    from curve_motion_ceiling import ranges, scaled

    from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier

    rng = np.random.default_rng(1212)
    edges = [
        Line([0, 0], [50, 0]),
        Arc([0, 0], [50, 0], 30),
        QuadBezier([0, 0], [18, 30], [50, 0]),
        CubicBezier([0, 0], [12, 5], [36, 12], [50, 0]),
    ]
    for edge in edges:
        lo, hi = scaled(edge)
        assert lo == pytest.approx(edge.length() * 0.6) and hi == pytest.approx(
            edge.length() * 1.4
        )
        assert ranges(edge)["mixed"][1] >= hi
        for _ in range(30):
            d = rng.normal(size=2)
            d *= 20 * rng.random() / np.linalg.norm(d, 1)
            measured = np.linalg.norm(d + [50, 0]) * edge.length() / 50
            assert lo <= measured <= hi
    with pytest.raises(ValueError):
        scaled(edges[0], -1)
