import numpy as np
import torch

from experiments.structure import predict_draft_roles as pred


def test_coherent_bundle_scores():
    bank = [[], [([2, 1], [0, 0], 3), ([6, 5], [0, 0], 1)], []]
    z = np.array([0.0, 2.0, 1.0, 0.0])
    logp = np.arange(14).reshape(2, 7).astype(float)
    out = pred.reweight(z, bank, {1: [1, 0]}, logp)
    np.testing.assert_allclose(out, [0, 7, 10, 0])
    assert pred.direct(torch.eye(7), torch.zeros((7, 7))) == [
        0,
        ["ease", 0, 0.0],
        ["ease", 1, 0.0],
        ["gather", 0, 1.1],
        ["gather", 1, 1.1],
        ["gather", 0, 1.1],
        ["gather", 1, 1.1],
    ]
