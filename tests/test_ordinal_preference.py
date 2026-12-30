import numpy as np
import pytest

from experiments.structure.ordinal_cover import Ordinal
from experiments.structure.ordinal_preference import alternatives, category


def test_tolerance():
    assert category(0, True) == "same"
    assert category(1e-6, False) == "other"
    assert category(0.001, True) == "strict"
    with pytest.raises(ValueError):
        category(-0.01, False)


def test_equivalent_other_source_and_missing_rank():
    keys = [("p",), ("p", "p")]
    vocab = [[(), (1, 1, 1, 0), (0, 1, 1, 1)], [(), ((1, 2, 0),), ((0, 1, 0),)]]
    model = Ordinal(keys, vocab, np.array([[1, 4], [1, 5]]))
    groups, same = alternatives(model, {"picks": [2, 1]})
    assert groups[-1] == [5] and not same
    short = Ordinal(keys, [vocab[0], vocab[1][:2]], np.array([[1, 4]]))
    assert alternatives(short, {"picks": [2, 1]}) == (None, False)
