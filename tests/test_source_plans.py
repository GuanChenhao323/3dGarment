import numpy as np
from scipy.sparse import csr_matrix

from experiments.structure import predict_source_plans as p


def test_cover_handles_duplicate_sources():
    x = csr_matrix(
        np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    )
    a, b = p.rank(x, np.array([0.6, 0.5, 0.7, 0.45]))
    assert a == [0, 2, 3, 1]
    assert b == [0, 1, 2, 3]


def test_restricted_cover_respects_port_requirements():
    keys = [("a",), ("b",), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (0, 1, 0)],
        [(), (1, 0, 0)],
        [(), ((0, 0, 0),), ((1, 0, 0),)],
    ]
    ctx = p.dec.Decoder(keys, vocab)
    z = np.array([0, 1, 10, 0, 1, 0, 1, 20], float)
    valid = np.ones(8, bool)
    valid[7] = False
    assert p.constrained(ctx, z, valid)["picks"] == [1, 1, 1]
    valid[6] = False
    assert "failure" in p.constrained(ctx, z, valid)
