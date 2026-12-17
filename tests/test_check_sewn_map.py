from check_sewn_map import check, gaps


def test_cyclic_start_openings_and_divisions():
    assert gaps([0, 1, 3], [3, 4, 1], 5, 5) == (True, True, True)
    assert gaps([0, 1, 3], [0, 1, 4], 5, 6) == (True, True, False)
    assert gaps([0, 1, 3], [0, 2, 3], 5, 5) == (True, False, False)
    assert not gaps([0, 1, 3], [3, 1, 4], 5, 5)[0]
    assert gaps([1], [2], 4, 4) == (True, True, True)


def test_reordered_stitch_ends_keep_flip():
    links = [{"stitch": 0, "source": "gt_match", "gt": [["b", 2], ["a", 1]]}]
    ref = {(("a", 1), ("b", 2)): 1}

    def audit(f):
        return check(
            {"x": 4, "y": 3}, {"a": 3, "b": 4}, [(("x", 1), ("y", 0), f)], ref, links
        )

    assert audit(1)["first"] == "preserved"
    assert audit(0)["first"] == "flip"
