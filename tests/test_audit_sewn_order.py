import pytest

pytest.importorskip("torch")
from audit_sewn_order import levels


def sample(ports=(0, 1, 3), flip=0, n=4):
    return (
        {"a": n, "b": 3, "c": 4, "d": 3},
        [(("a", i), (p, 0), flip) for i, p in zip(ports, ("b", "c", "d"), strict=True)]
        + [(("b", 1), ("c", 1), 0), (("c", 2), ("c", 3), 0)],
    )


def test_separate_free_gaps_order_and_direction():
    ref = sample()
    assert all(levels(sample((1, 2, 0)), ref).values())
    width = levels(sample((0, 1, 4), n=5), ref)
    assert width["collapsed"] and not width["exact"]
    gap = levels(sample((0, 2, 3)), ref)
    assert gap["oriented"] and not gap["collapsed"]
    flipped = levels(sample(flip=1), ref)
    assert flipped["sewn_order"] and not flipped["oriented"]
    swapped = levels(sample((1, 0, 3)), ref)
    assert swapped["incidence"] and not swapped["sewn_order"]


def test_isolated_panel_and_loop():
    a = sample()
    b = sample()
    b[1][-1] = (("c", 2), ("d", 1), 0)
    z = levels(a, b)
    assert z["both"] and not z["incidence"]
    b[0]["e"] = 3
    assert not levels(a, b)["both"]
    assert sum(levels(None, a).values()) == 0
