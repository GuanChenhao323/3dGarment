from audit_garment_modes import ceilings, hits


def test_different_local_winners():
    z = [{"codes": {"a": [1, 1], "b": [1, 0]}}, {"codes": {"a": [0, 0], "b": [1, 1]}}]
    assert ceilings(z, ["a", "b"]) == (1, 2)
    assert ceilings([], ["a", "b"]) == (0, 0)


def test_direction_and_mm():
    op = ["gather", ["p", 0], ["q", 1], 1.5]
    assert hits(["gather", 0, 1.51], op, 0, 180) == (1, 1)
    assert hits(["gather", 0, 1.51], op, 0, 1000) == (1, 0)
    assert hits(["gather", 1, 1.5], op, 0, 180) == (0, 0)
    assert hits(0, ["ease", *op[1:3], 0.03], None, None) == (1, 1)
