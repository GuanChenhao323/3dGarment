from experiments.structure.draw_verified_edits import choose, edit


def test_one_verified_parent_per_image():
    def pick(a, b):
        return choose({"keep": {"signed_verified": a}, "soft": {"signed_verified": b}})

    assert [pick(1, 1), pick(1, 0), pick(0, 1), pick(0, 0)] == [
        "keep",
        "keep",
        "soft",
        "skip",
    ]


def test_nearest_ease_response_and_donor_direction():
    a, b = ("d", 1), ("r", 0)
    op = ["ease", a, b, 0.125]
    assert edit.response(op, b, 80, 88) == 88
    assert edit.response(op, b, 80, 100) == 90
    assert edit.response(op, a, 90, 76) == 80
    assert edit.response(["gather", b, a, 1.5], a, 90, 76) == 135
