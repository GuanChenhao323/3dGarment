import numpy as np

from experiments.structure.command_windows import Windows


def test_two_rare_gathers_beat_equality_only_on_short_receiver():
    lut = [0, ["gather", 0, 1.1], ["gather", 1, 1.1], ["gather", 0, 1.14]]
    w = Windows(lut)
    p = np.log(np.tile([0.4, 0.3, 0.01, 0.29], (2, 4, 1)))
    intervals = w.intervals(np.array([[900, 100], [100, 900]]))
    gate = np.log(np.full(4, 0.25))
    original, shared, _, _ = w.choose(gate, p, intervals)
    assert original == shared
    assert original[1] == 0 and original[0][:2] == ["gather", 0]
    assert all(abs(original[0][2] - r) * 100 / r <= 3 for r in [1.1, 1.14])
    held = w.choose(gate, p, intervals, [0, lut[2]])[0]
    assert held == [0, lut[2]]


def test_interval_optimum_against_all_endpoints():
    rng = np.random.default_rng(777)
    codes = [0, *[["ease", 1, float(v)] for v in np.linspace(0, 0.1, 21)]]
    w = Windows(codes)
    n = 60
    p = rng.dirichlet(np.ones(len(codes)), size=n)
    lengths = rng.uniform(1, 850, size=(n, 2))
    bounds = w.intervals(lengths)
    result = w.choose(
        np.log(np.full(4, 0.25)), np.log(np.repeat(p[:, None, :], 4, axis=1)), bounds
    )[0]
    for i, cmd in enumerate(result):

        def weight(value, i=i):
            return sum(
                p[i, j]
                for j, t in enumerate(codes)
                if t and abs(value - t[2]) * lengths[i, 0] / (1 + t[2]) <= 3.0000001
            )

        actual = p[i, 0] if not cmd else weight(cmd[2])
        expected = max(p[i, 0], max(weight(t) for t in bounds[1][i, 1:]))
        assert abs(actual - expected) < 1e-8
