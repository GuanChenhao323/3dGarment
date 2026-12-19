import pytest
from draw_protected_gathers import choose


def test_threshold_and_preservation():
    g = ["gather", 1, 1.8]
    h = ["gather", 0, 1.3]
    decision = choose(
        [0.9, 0.89999, 0.1, 0.10001, 0.96, 0.97, 0.01],
        [0, 0, h, h, h, g, 0],
        [g, h, 0, 0, g, h, 0],
    )
    assert decision["restore"] == [g, 0, h, h, h, g, 0]
    assert decision["protect"] == [g, 0, 0, h, h, g, 0]
    assert g == ["gather", 1, 1.8]


@pytest.mark.parametrize(
    "mass,command",
    [(0.98, 0), (0.05, ["gather", 0, 1.2]), (-0.01, 0), (float("nan"), 0)],
)
def test_inconsistent(mass, command):
    with pytest.raises(ValueError):
        choose([mass], [0], [command])
    with pytest.raises(ValueError):
        choose([0.5], [], [0])


def test_indirect_effects():
    from grade_protected_gathers import compare

    g = ["gather", 0, 1.2]
    before = [0, 0, 0, 0, 0]
    after = [g, g, g, 0, g]
    t = compare(before, after, [(0, 0), (1, 1), (2, None), (3, None)], {1, 2}, {0, 3})
    assert t["switches"] == 4 and t["matched"] == 3 and t["true_sites"] == 2
    assert t["donor_after"] == 1 and not t["donor_before"]
    assert t["true_gain"] == 1 and t["true_loss"] == 1
    assert t["other_gain"] == 1 and t["local_loss"] == 2
    with pytest.raises(ValueError):
        compare([g], [["gather", 1, 1.2]], [], set(), set())
