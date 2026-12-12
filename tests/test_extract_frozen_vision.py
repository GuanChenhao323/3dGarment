from pathlib import Path
from tempfile import TemporaryDirectory

import extract_frozen_vision as m
import numpy as np
import pytest


def test_quadrants():
    x = np.broadcast_to(np.arange(64)[:, None], (64, m.DIM))
    y = m.pool(x)
    assert y[:, 0].tolist() == [13.5, 17.5, 45.5, 49.5]
    np.testing.assert_allclose(y.mean(0), x.mean(0))
    with pytest.raises(ValueError):
        m.pool(x[:32])


def test_order_and_cache(monkeypatch):
    with TemporaryDirectory() as root:
        tmp_path = Path(root)
        src = tmp_path / "image"
        src.write_bytes(b"test")
        monkeypatch.setattr(m, "encode", lambda *args: np.zeros((4, m.DIM), np.float32))
        p = tmp_path / "im.npy"
        rows = [(0, src)]
        sha = m.hashlib.sha256(m.hashlib.sha256(b"test").digest()).hexdigest()
        with pytest.raises(ValueError):
            m.block(rows, p, "x", None, None, "wrong")
        assert not p.exists()
        m.block(rows, p, "x", None, None, sha)
        src.unlink()
        m.block(rows, p, "x", None, None, sha)
        with pytest.raises(ValueError):
            m.block(rows, p, "x", None, None, "wrong")
