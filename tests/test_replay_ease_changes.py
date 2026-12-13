from replay_ease_changes import edits


def test_interventions():
    a, b, c, d, e, f = ([f"p{i}", 0] for i in range(6))
    codes = [["ease", 1, 0.1], ["ease", 1, 0.2], ["gather", 1, 1.2]]
    plans, cnt = edits(
        [[a, b, 0], [c, d, 1], [e, f, 1]],
        codes,
        [["ease", a, b, 0.05], ["seam_equal", c, d], ["ease", e, f, 0.2]],
    )
    assert cnt == {"wrong_type": 1, "reversed": 1, "right_side": 0, "too_large": 1}
    assert plans["mask"] == [codes[0], 0, codes[2]]
    assert plans["direction"] == [["ease", 0, 0.1], 0, codes[2]]
    assert plans["limit"] == [["ease", 0, 0.05], 0, codes[2]]
