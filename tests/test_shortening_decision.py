import numpy as np
import pytest
from draw_shortening_decision import K, U, choose, cost
from seam_scale_conflicts import loss


def test_same_donor_matrix():
    a, b = ("left", 0), ("right", 3)
    for d, r in ((900, 300), (31, 304), (124, 98)):
        z = cost(d, r)
        assert np.allclose(z, z.T) and not z.diagonal().any()
        for i in range(0, K, 8):
            for j in range(0, K, 7):
                ops = [["gather", a, b, 1.0 / U[t]] for t in (i, j)]
                assert z[i, j] == pytest.approx(loss((a, b), ops, (d, r)))


def test_choice_ties_and_risk():
    rng = np.random.default_rng(1212)
    p = rng.dirichlet(np.ones(K))
    assert len(set(choose(np.log(p), 2.0, 2.0).values())) == 1
    for d, r in ((510, 270), (220, 100), (300, 400)):
        actions = choose(np.log(p), d, r)
        loss = cost(d, r) @ p
        assert loss[actions["shortening"]] <= min(loss) + 1e-12
        hit = np.array([p[abs(U - x) * d <= 3].sum() for x in U])
        assert hit[actions["window"]] >= max(hit) - 1e-12
    with pytest.raises(ValueError):
        choose(np.zeros(K), 150.0, 100.0)
    with pytest.raises(ValueError):
        choose(np.log(p), 0.0, 12.0)
