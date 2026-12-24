from experiments.structure import grade_graph_vote as g


def test_first_obstruction():
    row = {
        "drawing_failed": 1,
        "oriented": 0,
        "complete": 0,
        "signed": 0,
        "signed_verified": 0,
    }
    for field, stage in zip(tuple(row), g.STAGES[:-1], strict=True):
        assert g.stage(row) == stage
        row[field] = int(field != "drawing_failed")
    assert g.stage(row) == "verified"


def test_two_scales_and_fidelity():
    z = {
        "signed_verified": 2,
        "signed_joint": 1,
        "t1_fail": 3,
        "iou_ppm": 400000000,
        "f1_ppm": 400000000,
    }
    a = {
        "first": z,
        "vote": dict(z, signed_verified=3, signed_joint=2, iou_ppm=399500000),
    }
    h = {"first": {"signed": 1, "reached": 1}, "vote": {"signed": 3, "reached": 1}}
    assert not g.decision(a, h, "first")
    h["vote"]["reached"] = 2
    assert g.decision(a, h, "first")
    a["vote"]["iou_ppm"] -= 1
    assert not g.decision(a, h, "first")


def test_shared_ownership_and_transfers(monkeypatch):
    monkeypatch.setattr(g, "contrast", lambda *args: [])
    rows = []
    for i in range(500):
        scores = {}
        for arm, hit in (
            ("joint", i < 316),
            ("first", i < 308),
            ("vote", 8 <= i < 338),
        ):
            for m in g.METHODS:
                z = dict.fromkeys(g.FIELDS, 0)
                z.update(incidence=int(hit), oriented=int(hit), drawing_failed=0)
                scores[arm + "_" + m] = z
        rows.append(
            {
                "scores": scores,
                "contour": i,
                "required": i < 338,
                "novel": i < 42,
                "unseen": i < 111,
            }
        )
    a, b, *_ = g.tables(rows)["graph_vote_transfer.csv"]
    assert a["matching"] == 30 and b["matching"] == 8 and a["verified"] == 0
