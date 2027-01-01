from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from experiments.structure.fit_heldout_height import norm, save


def test_suffix_is_not_used_to_fit_normalization():
    x = np.arange(36, dtype=np.float32).reshape(12, 3)
    a, m, s = norm(x, 8)
    x[8:] = -50
    b, u, v = norm(x, 8)
    assert np.array_equal(m, u) and np.array_equal(s, v)
    assert (a[:8] == b[:8]).all() and (a[8:] != b[8:]).all()
    with pytest.raises(ValueError):
        norm(x, 12)


def test_keep_first_artifact_and_remove_staging_file():
    with TemporaryDirectory() as folder:
        dst = Path(folder) / "model.pt"
        save(dst, lambda f: f.write(b"abc"))
        with pytest.raises(ValueError):
            save(dst, lambda f: f.write(b"xyz"))
        assert dst.read_bytes() == b"abc" and list(dst.parent.iterdir()) == [dst]
