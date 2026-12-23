import numpy as np
import pytest

from experiments.structure import predict_role_tree as t


def test_joint_mass_and_refitting():
    z = {
        t.ROOT: {0: 0.35, 1: 0.18, 2: 0.17, 3: 0.14, 4: 0.16},
        t.SLACK: {1: 0.1, 2: 0.1, 3: 0.55, 4: 0.25},
        t.EASE: {1: 0.8, 2: 0.2},
        t.GATHER: {3: 0.6, 4: 0.4},
    }
    assert t.decisions(z) == (0, 1, 4, 3, 0)
    z[t.ROOT][0] = 0.75
    assert t.decisions(z) == (0, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        t.choose({}, (t.GATHER,))


def test_missing_roles_are_not_zero_score_candidates():
    assert t.leaf({4: -0.1}, t.ROOT) == 4
    assert t.decisions({t.ROOT: {0: 1.0}}) == (0,) * 5
    x = ((3, 4, 1), (), ())
    samples = [(0, x, 1), (1, x, 2)]
    fit = t.fit_tree(samples, np.tile(np.eye(2), (250, 1)))
    assert fit[t.ROOT] is fit[t.SLACK] is fit[t.EASE]
    assert t.GATHER not in fit
    assert t.vote(fit, x, 0) == (1,) * 7
    assert t.vote(fit, x, 1) == (2, 2, 2, 2, 2, 1, 2)
