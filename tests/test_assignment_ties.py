import numpy as np
from assignment_ties import robust


def test_margin_separates_only_distinguishable_targets():
    c = np.ones((2, 2))
    d = np.array([[0.0, 10.0], [10.0, 0.0]])
    assert len(robust(c, d, [])) == 1
    assert len(robust(c, d * 0, [])) == 0
    assert robust(c, d, [1]) == [1]
