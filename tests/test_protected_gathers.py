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
