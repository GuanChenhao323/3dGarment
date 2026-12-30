import pytest

from experiments.structure.contact_dictionary import checks, levels


def test_implication_with_different_witnesses():
    q = levels(3, 2, 1)
    assert q["order"] and q["donor"] and q["shared"] and not q["median"]
    s = {"oriented": 1, "exact": 0, "full": 0, "exact_full": 0}
    assert not checks(q, s, "sewn")["eligible"]
    assert checks(levels(4, 4, 4), s, "sewn") == {
        "signed": 1,
        "eligible": 1,
        "emitted": 0,
    }
    assert checks(levels(4, 4, 4), s, "exact")["signed"] == 0
    with pytest.raises(ValueError):
        checks(q, {**s, "full": 1}, "sewn")


def test_unresolved_levels_and_non_nested_support():
    for v in [(-1, 0, 0), (3, 4, 1), (2, 1, 1), (3, 0, 1), (3, 3, 0)]:
        with pytest.raises(ValueError):
            levels(*v)
