import numpy as np
from execute_program_capacity import attribution


def test_releasing_a_number_cannot_fix_wrong_direction():
    side = np.array([[False, True]])
    assert attribution([{"side": side, "three": side}], [["ease", "gather"]]) == [
        0,
        0,
        0,
        0,
    ]


def test_whole_vector_numeric_release_respects_different_causes():
    labels = [["gather", "ease"]]

    def test(entries):
        return attribution(
            [
                {
                    "side": np.ones_like(entries, dtype=bool),
                    "three": np.array(entries, dtype=bool),
                }
            ],
            labels,
        )

    assert test([[1, 1]]) == [1, 1, 1, 1]
    assert test([[1, 0]]) == [1, 0, 1, 0]
    assert test([[0, 1]]) == [0, 1, 1, 0]
    assert test([[0, 0]]) == [0, 0, 1, 0]
    assert test([[1, 0], [0, 1]]) == [1, 1, 1, 0]
