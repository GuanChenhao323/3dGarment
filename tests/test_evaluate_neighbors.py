from experiments.structure.evaluate_neighbors import ARMS, decision, errors


def test_wrong_partner_is_distinct_from_wrong_side():
    a, b, c, d = [(p, 0) for p in "abcd"]
    sizes = {p: 3 for p in "abcd"}
    t = (sizes, [(a, b, 0), (c, d, 0)])
    f = (sizes, [(b, a, 1), (d, c, 0)])
    w = (sizes, [(a, c, 1), (b, d, 0)])
    x = errors(f, t, t)
    assert x["panel_ends"] == x["partner_ends"] == 0
    assert x["flip_ends"] == 2 and x["flip_only"] == 1
    y = errors(w, t, t)
    assert y["panel_ends"] == y["partner_ends"] == 4
    assert y["flip_only"] == 0 and y["changed_with_same_mask"] == 1
    assert errors(({}, []), t, t)["absent"] == 4


def test_separate_diagnostic_and_promotion():
    s = {
        (k, tag, m): {"oriented": 1, "full": 0}
        for k, arms in ARMS.items()
        for m in arms
        for tag in ("all", "novel")
    }
    s["assisted", "novel", "neighbor"]["oriented"] = 6
    s["image", "all", "neighbor"]["oriented"] = 11
    assert decision(s) == {"assisted": 1, "image": 0, "promote": 0}
    s["image", "novel", "neighbor"]["oriented"] = 2
    s["image", "all", "bundles"]["full"] = 1
    assert decision(s) == {"assisted": 1, "image": 1, "promote": 0}
