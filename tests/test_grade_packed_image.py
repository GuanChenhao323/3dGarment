from experiments.structure import grade_packed_image as g


def test_addresses_distinguish_order_flip_and_boundary():
    a = g.addresses(({"x": 3, "y": 4}, [(("x", 1), ("y", 0), 0)]))
    b = g.addresses(({9: 4, 7: 3}, [((7, 0), (9, 1), 1)]))
    assert a["pair"] == b["pair"] and a["ports"] == b["ports"]
    assert not a["signed_pair"] & b["signed_pair"] and a["ends"] & b["ends"] == {7}


def test_overflow_remains_in_denominator():
    got = g.score({"failure": "Too many actions", "count": 3}, ({"x": 3}, []), None)
    assert got.pop("count") == 1 and not any(got.values())


def test_wrong_donor_does_not_pass():
    codec = g.draw.codec
    plan = codec.compile_plan(
        [4], [((0, 0), (0, 1), 1, ["ease", 1, 0.2]), ((0, 2), (0, 3), 0, 0)]
    )
    target = g.grade.named(plan)
    truth = g.grade.rings(
        g.grade.annotated(
            target,
            truth={
                ((0, 0), (0, 1)): ("ease", (0, 0), 0.2, 10.0),
                ((0, 2), (0, 3)): ("seam_equal", (0, 2), None, 10.0),
            },
        ),
        True,
    )
    raw = {
        "panels": [
            {
                "name": "p000",
                "verts": [[0, 0], [10, 0], [10, 10], [0, 10]],
                "edges": [["line"]] * 4,
                "place": [0] * 6,
            }
        ],
        "stitches": plan["stitches"],
        "meta": {"units": "mm", "compact_mirror": 0, "n_panels": 1, "n_stitches": 2},
    }
    result = g.score({"count": 4, "plan": plan, "drawing": raw}, target, truth)
    assert result["oriented"] == result["kind"] == 1
    assert result["directed"] == result["full"] == 0
