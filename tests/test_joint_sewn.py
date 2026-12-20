import pytest

from experiments.structure.joint_sewn import passes, stage, transfer


def test_keep_island_and_donor():
    links = [[["z", 0], ["a", 1], 1], [["a", 2], ["z", 1], 0]]
    panels = [{"name": p, "edges": [0] * 3} for p in "zma"]
    g = {"panels": panels, "stitches": links}
    x = ["ease", 1, 0.05]
    q = {"graph": g, "votes": {m: {"ops": [x, 0]} for m in ("named", "ordinal")}}
    obj = {
        "meta": {},
        "panels": [
            {"name": f"p{i:03d}", "edges": [0] * 3, "verts": [[0, 0], [1, 0], [0, 1]]}
            for i in range(3)
        ],
        "stitches": [[["p000", 2], ["p002", 1], 0], [["p002", 0], ["p000", 1], 1]],
    }
    assert transfer(q, obj)["ordinal"] == [0, x]
    obj["stitches"][0][2] = 1
    with pytest.raises(ValueError):
        transfer(q, obj)


def test_joint_gate_and_transitions():
    d = {"joint": 3, "verified": 0, "t1_fail": 0, "iou_ppm": -500000, "f1_ppm": 0}
    assert passes(d, 500) and not passes({**d, "joint": 2}, 500)
    assert [
        stage({"structural": {"named": x, "ordinal": y}})
        for x, y in [(4, 3), (3, 4), (4, 4), (1, 1)]
    ] == ["loss", "gain", "both", "neither"]
