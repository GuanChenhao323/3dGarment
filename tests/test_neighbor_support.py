from neighbor_support import coverage, decision


def test_image_and_vector_restrictions_intersect():
    rows = [((1,), [0], None), ((3,), [1], None), ((3,), [2], None)]
    result = coverage(rows, (3,), lambda t, r: r[0] != 1, {0, 1}, {1, 2})
    assert result == [True, True, True, True, False, True]


def test_support_loss_partition():
    d = {"full": 15, "observed": 14, "near": 8, "joint": 0}
    z = decision({"near": 85, "shifted": 85}, d)
    assert z == {
        "median_loss": 1,
        "shortlist_loss": 6,
        "ranking_loss": 8,
        "next": "input",
    }
    assert decision({"near": 86, "shifted": 85}, d)["next"] == "ranking"
