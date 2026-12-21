import pytest

from experiments.structure import contact_value_support as m


def test_interpolated_and_observed_values():
    key = ("a", "b", 0, 1, 1)
    bank = [(key, [[1, 1.0, 2]])]
    src = {(key, 1): [0.0, 2.0]}

    def values(w):
        return [row[1] for row in m.expand(bank, src, w)[0][1]]

    assert values(1) == [1.0] and values(3) == [0.5, 1.0, 1.5]
    assert values(0) == [0.0, 1.0, 2.0]
    assert set(values(7)) <= set(values(15))
    with pytest.raises(ValueError):
        m.expand(bank, {(key, 1): [0.0, 3.0]}, 1)


def test_monotonicity_is_per_design():
    samples = {w: {("a", "b"): [2, 0]} for w in m.WIDTHS}
    assert len(m.summarize(samples)) == 5
    samples[3]["a", "b"] = [1, 1]
    with pytest.raises(ValueError):
        m.summarize(samples)
