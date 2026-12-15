import numpy as np
from reorder_stitch_requests import one_move, role


def test_move():
    assert one_move(np.zeros((5, 5), dtype=int)) == list(range(5))
    assert one_move(np.eye(4, dtype=int)[[0, 2, 3, 1]]) == [0, 2, 3, 1]
    assert one_move(np.eye(4, dtype=int)[[2, 0, 1, 3]]) == [2, 0, 1, 3]
    assert one_move(np.empty((0, 0))) == []
    assert (
        role(["gather", 1, 1.3]) == role(["gather", 1, 1.1]) != role(["gather", 0, 1.3])
    )
    assert role(0) == ("seam_equal", 0)
