from experiments.structure.predict_command_counts import choose


def test_joint_constraints_and_shift():
    states = {(6, 2), (8, 0)}
    classes = [[0, 0], [0, 2], [2, 0]]
    assert choose(states, classes, [20, 0, 0]) == (6, 2)
    assert choose(states, classes, [20, 0, 1]) == (8, 0)
    assert choose(states, [[0, 0]], [20]) is None
