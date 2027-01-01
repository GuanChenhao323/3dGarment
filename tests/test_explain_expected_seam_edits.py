import numpy as np
import pytest

from experiments.structure.explain_expected_seam_edits import decompose


def test_trade_off_pair_support_for_less_ambiguity():
    # Raw probability of a match drops from .9 to .8, but correct-role mass rises .5 to .7.
    edge = np.array([0.8, 0.6])
    joint = np.array([0.0, 0.4])
    assert np.allclose(decompose(edge, joint, [0], [1]), [0.2, 0.4, 0.6])
    with pytest.raises(ValueError):
        decompose(edge, joint, [1], [0])
    with pytest.raises(ValueError):
        decompose(edge, np.array([0.0, 0.9]), [0], [1])
