import pytest
from audit_ordered_instructions import annotated, rings

from experiments.structure import grade_visual_seam_votes as g


def test_cyclic_requires_one_consistent_placement():
    links = [(("a", 0), ("b", 0), 1)]
    data = ({"a": 2, "b": 1}, links)
    t = annotated(data, ops=[0])
    targets = (rings(t, True), rings(t, False))
    assert all(g.cyclic(data, [0], *targets).values())
    got = g.cyclic(({"a": 3, "b": 1}, links), [0], *targets)
    assert got["full"] and not got["positions"] and not got["common"]
    wrong = g.cyclic(data, [["ease", 0, 0.05]], *targets)
    assert wrong["positions"] and not wrong["kind"] and not wrong["common"]


@pytest.mark.parametrize(
    ("margin", "lo", "delta", "ok"),
    [(5, 1, -2000, 1), (5, 1, -2001, 0), (4, 1, 0, 0), (6, 0, 0, 0)],
)
def test_gate(margin, lo, delta, ok):
    scores = [
        {
            "method": k,
            "support": "all",
            "joint": 80 + (margin if k == "pooled" else 0),
            "verified": 90,
            "t1_fail": 6,
        }
        for k in g.METHODS
    ]
    pairs = [
        {
            "support": "all",
            "control": "program",
            "metric": m,
            "lo_ppm": lo,
            "delta_ppm": delta,
        }
        for m in ("joint", "iou_ppm", "f1_ppm")
    ]
    assert g.gate(scores, pairs) == {"gain": margin, "advance": ok}
    next(v for v in scores if v["method"] == "frequency")["joint"] = 80 + margin
    assert not g.gate(scores, pairs)["advance"]
