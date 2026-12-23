import pytest

from experiments.structure import port_profiles as z


def test_new_contact_bonus():
    def f(v, kind="profile"):
        return z.feature("a", v, kind)

    assert f("aabbbd") == f("aaerrr")
    assert f("aabbbd", "named") != f("aaerrr", "named")
    assert f("aabb") != f("ccbb")
    assert z.bonus([f("ccbb"), f("aabb"), f("")], {f("ccdd")}).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        f("", "other")
