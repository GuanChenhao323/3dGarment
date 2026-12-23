import pytest

from experiments.structure import accept_port_projection as a


@pytest.mark.parametrize(
    "before,after,complete,subset",
    [
        ({1, 2}, {1}, False, True),
        ({1, 2}, {3}, False, False),
        ({1}, {1}, False, False),
        (set(), set(), True, True),
        ({1}, set(), True, True),
        (set(), {1}, False, False),
    ],
)
def test_decide(before, after, complete, subset):
    assert a.decide(before, after) == {
        "always": True,
        "complete": complete,
        "subset": subset,
    }
