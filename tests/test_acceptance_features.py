import numpy as np

from experiments.structure.acceptance_features import command_stats, decision, fit


def test_commands():
    logp = np.log([0.1, 0.9])
    x = command_stats([(logp, [[[0], [0.0], 12], [[5], [0.25], 3]])])
    assert x[:2] == [1, 1] and x[-3:] == [1, 0.25, 1]
    assert np.isclose(x[2], -np.log(0.9))
    assert command_stats([]) == [0] * len(x)


def test_accept_only_positive_change_and_break_ties_by_list_order():
    rows = [
        {"structural": [x], "commands": [0], "id": i} for i, x in enumerate([-1, 0, 1])
    ]
    data = rows * 10
    model = fit(data, [-1, 0, 1] * 10, "structural")
    assert decision([], "structural", model)["chosen"] == -1
    assert decision(rows[:2], "structural", model)["chosen"] == -1
    assert decision([dict(rows[2], id=5), *rows], "structural", model)["chosen"] == 5
    assert (
        fit([dict(r, commands=[42]) for r in data], [-1, 0, 1] * 10, "structural")
        == model
    )


def test_shuffle_is_reproducible():
    rows = [{"structural": [i % 3], "commands": [i / 3], "id": i} for i in range(30)]
    args = (rows, [-1, 0, 1] * 10)
    assert fit(*args, "shuffle") == fit(*args, "shuffle") != fit(*args, "commands")
