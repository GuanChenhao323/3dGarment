import numpy as np
import pytest


def test_bias(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.predict_image_center import correct

    z = np.array([[1.0, 5.0, 3.0, 2.0], [4.0, 7.0, 1.0, 2.0]])
    mu = np.array([1.0, 2.0, 3.0, 4.0])
    counts = np.array([0, 8, 7, 1])
    fixed = correct(z, mu, counts)
    for arm, prior in [("center", mu), ("frequency", np.log((counts + 0.5) / 9))]:
        adj = fixed[arm]
        # Feasible layouts choosing one of two alternatives in each slot.
        for i in range(2):
            for j in range(2, 4):
                b = adj[:, i] + adj[:, j] - adj[:, 0] - adj[:, 2]
                a = z[:, i] + z[:, j] - z[:, 0] - z[:, 2]
                np.testing.assert_allclose(
                    b, a - (prior[i] + prior[j] - prior[0] - prior[2]) / 8, atol=1e-12
                )
        np.testing.assert_allclose(adj[1] - adj[0], z[1] - z[0])
    with pytest.raises(ValueError):
        correct(z, mu, -counts)
