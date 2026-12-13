import numpy as np
from permute_same_program import experiment, matrix


def test_swap_whole_design_and_keep_reference_lengths():
    x = np.array(
        [
            [[100, 50, 0.5, 0.5, 0.5, 0.5], [60, 30, 0.5, 0.5, 0.5, 0.5]],
            [[200, 150, 0.75, 0.75, 0.75, 0.75], [120, 90, 0.75, 0.75, 0.75, 0.75]],
        ]
    )
    n, m = matrix(x, False)
    assert n == 4 and m[0, 0, 0, 0] == 2 and m[0, 1, 0, 0] == 0
    assert m[0, 1, 0, 1] == 40 and m[1, 0, 0, 1] == 80
    row = experiment([x], True)[0]
    assert row["hits"] == 4 and row["null_hits_milli"] == 2000
    x[0, 0, 1] = 80
    assert matrix(x, True)[0] == 2
