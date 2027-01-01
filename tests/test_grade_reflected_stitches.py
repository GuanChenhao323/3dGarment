from experiments.structure.grade_reflected_stitches import annotated, library, local


def test_distinguish_fixed_from_partner_and_reversed_donor():
    sizes = dict.fromkeys("ab", 5)
    edges = [
        (("a", 0), ("b", 4), 0, 0),
        (("a", 1), ("a", 2), 1, ["ease", 0, 0.05]),
        (("b", 2), ("b", 3), 1, ["ease", 1, 0.05]),
    ]
    z = library(sizes, [("a", "b")], annotated(sizes, edges))
    assert z["eligible"] == 3 and z["fixed"] == 1 and z["amount"] == 2
    edges[-1][-1][1] = 0
    z = library(sizes, [("a", "b")], annotated(sizes, edges))
    assert z["kind"] == 2 and not z["side"]


def test_check_partner_flip_and_amount_at_receiver():
    expected = {("a", 1): (("b", 2), 1, ("gather", True, 1.5, 150.0))}
    for value, flag in ((1.52, 1), (1.54, 0)):
        r = local([(("a", 1), ("b", 2), 1, ["gather", 0, value])], expected)
        assert r["side"] == 1 and r["full"] == flag
    assert not local([(("a", 1), ("b", 2), 0, 0)], expected)["flip"]
