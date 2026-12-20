import numpy as np
from predict_address_neighbors import neighbors


def test_ties_vote_by_fraction_not_order():
    scores = np.array([1, 0.5, 0.5, 0.5, 0.5])
    labels = np.array([2, 1, 1, 1, 2])
    assert neighbors(scores, labels, 2) == 2
    assert neighbors(scores[::-1], labels[::-1], 2) == 2
    assert neighbors(scores, labels, 5) == 1
    assert neighbors(scores, labels, 3) == 1
