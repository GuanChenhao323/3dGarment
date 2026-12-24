import numpy as np
import pytest

from experiments.structure import reader_coverage as s


def test_disjoint_opportunities():
    tags = np.array(s.BUCKETS)
    e = np.zeros((4, 6))
    g = e.copy()
    e[1, 2:4] = 1
    g[2, 2] = 1
    z = {"least_E": e, "full_G": g}
    assert s.decision(tags, z) == {
        "missed": 1,
        "reverse": 1,
        "verified_only": 0,
        "priority": 1,
    }
    e[3, 2] = 1
    assert s.decision(tags, z)["priority"] == 0


def test_paths():
    rng = np.random.default_rng(2026)
    z = {k: rng.random((4, 6)) for k in s.ARMS}
    d = s.contrasts(z)
    assert np.allclose(d["least_interaction"], d["least_EC"] - d["least_PG"])
    assert np.allclose(
        d["least_E_full_G"], d["least_E_equal"] - d["full_E_equal"] + d["full_EG"]
    )


def test_incomplete():
    assert not any(s.score(None, 0))
    with pytest.raises(ValueError):
        s.score(None, 1)
    with pytest.raises(ValueError):
        s.score([1] * len(s.grade.FIELDS), 0)
    with pytest.raises(ValueError):
        s.tables([])
