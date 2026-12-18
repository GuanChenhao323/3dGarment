from probe_length_swaps import comparison, overlap, swap


def test_closed_swap_requires_same_mask():
    a, b, c, d = ("a", 0), ("a", 1), ("b", 0), ("b", 1)
    masks = {("a",): (1, 1), ("b",): (1, 1)}

    def plan(mask, links):
        return {"budgets": {"a": {"mask": mask}, "b": {"mask": [1, 1]}}, "links": links}

    u = plan([1, 1], [(a, c, 0), (b, d, 0)])
    v = plan([1, 1], [(a, d, 0), (b, c, 0)])
    assert overlap(u, v, masks) == {
        "different": 4,
        "common": 4,
        "available": 4,
        "closed": 1,
    }
    assert overlap(u, v, {})["available"] == 0
    v["budgets"]["a"]["mask"].append(0)
    assert not overlap(u, v, masks)["common"]


def test_swap_respects_attachment_side():
    a, b, c, d = ("a", 0), ("a", 1), ("b", 0), ("b", 1)
    lens = {a: [200] * 4, b: [100] * 4, c: [100] * 4, d: [200] * 4}
    truth = {(a, c): ("gather", a, 2, 100), (b, d): ("gather", d, 2, 100)}
    t = swap((a, c), (b, d), lens, truth)
    assert t["unequal"] == 1
    assert t["scores"] == [[[1, -1]] * 4] * 2
    assert comparison(100, 100, 100, 100, 0, 0) == 0
    assert comparison(100, 190, 300, 210, 0, 0) == 0


def test_exact_zero_is_retained():
    from probe_length_swaps import loss

    assert loss(0, 0, 0) == 0
    assert loss(0, 16, ["gather", 1, 2]) == 0.5
    assert loss(16, 0, ["gather", 0, 2]) == 0.5
    assert comparison(0, 0, 25, 25, 0, 0) == 1
