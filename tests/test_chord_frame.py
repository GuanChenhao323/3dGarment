import pytest

from experiments.structure.draw_chord_frame import unchanged
from experiments.structure.grade_chord_frame import gate


def test_only_vertices_can_move():
    def draw(flip=1, v=0, c=1):
        return {
            "status": "ok",
            "geometry": {
                "panels": [{"edges": [c], "verts": [v]}],
                "stitches": [[0, 1, flip]],
            },
        }

    unchanged(draw(), draw(v=2))
    with pytest.raises(ValueError):
        unchanged(draw(), draw(flip=0))
    with pytest.raises(ValueError):
        unchanged(draw(), draw(c=3))


def test_no_trade_of_signed_gains_for_damaged_outlines():
    a = {
        "signed_verified": 111,
        "signed_joint": 87,
        "t1_fail": 80,
        "f1_ppm": 384709500,
        "iou_ppm": 370497000,
    }
    b = {
        **a,
        "signed_verified": 112,
        "signed_joint": 88,
        "iou_ppm": a["iou_ppm"] - 500000,
    }
    assert gate(a, b, 500)
    for k, v in (
        ("t1_fail", 81),
        ("signed_verified", 111),
        ("signed_joint", 87),
        ("iou_ppm", b["iou_ppm"] - 1),
    ):
        assert not gate(a, {**b, k: v}, 500)
