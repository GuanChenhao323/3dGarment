from experiments.structure.audit_neighbor_choices import commands


def test_direction_survives_storage_order():
    a, b = ("a", 1), ("b", 3)
    x = commands(({}, [(a, b, 0)]), [["ease", 1, 0.2]])
    assert x == commands(({}, [(b, a, 0)]), [["ease", 0, 0.2]])
    assert x != commands(({}, [(b, a, 0)]), [["ease", 1, 0.2]])
    assert x != commands(({}, [(b, a, 1)]), [["ease", 0, 0.2]])
