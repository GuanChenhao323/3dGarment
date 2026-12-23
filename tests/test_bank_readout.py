import pytest

from experiments.structure import bank_readout as b


def test_donor_and_tie_replay():
    key = ("a", "b", 1, 0)
    bank = {key: (4, {3: 1.4, 4: 1.2})}
    local = {key: {4: [0.3, 0.5], 3: [0.3, 0.1]}}
    choices = b.unpack(b.select(bank, local, 0), bank)
    plan = {
        "slots": {"a": ["line"], "b": ["line"]},
        "stitches": [[["a", 0], ["b", 0], 0]],
        "operations": [["gather", 0, 1.4]],
    }
    assert b.verify(plan, choices) == 1
    with pytest.raises(ValueError):
        b.verify(plan, b.unpack(b.select(bank, local, 1), bank))
    with pytest.raises(ValueError):
        b.unpack([], bank)
    with pytest.raises(ValueError):
        b.unpack([[list(key), 4, 1.4]], bank)
