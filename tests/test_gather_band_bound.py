import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gather_band_bound import certificate, widen
from shared_endpoint_bound import lower, model

from tests.test_shared_endpoint_bound import chain


def test_interval():
    p, v = chain()
    ops = [["gather", a, b, 2.0] for _, a, b in v]
    orig = model(p, ops, 0)

    def test(lo, hi):
        arr = widen(orig, ops, dict.fromkeys((0, 1), (lo, hi)))
        r = certificate(arr)
        if r["status"] == "excluded":
            assert lower(arr, r["dual"]) == pytest.approx(r["bound"])
        return r["bound"]

    assert test(2, 2) == pytest.approx(10)
    assert test(1.1, 1.25) == pytest.approx(20)
    assert test(1.6, 1.8) == pytest.approx(0)
    assert test(1.1, math.inf) == pytest.approx(0)
    assert test(2, math.inf) == pytest.approx(10)
    with pytest.raises(ValueError):
        test(2, 1.5)
    with pytest.raises(ValueError):
        widen(orig, ops, {})
    assert certificate(orig)["bound"] == pytest.approx(10)


def test_interleaving():
    p, v = chain()
    ops = [v[0], ["gather", *v[1][1:], 1.4]]
    a = model(p, ops)
    b = widen(a, ops, {1: (1.4, 1.4)})
    assert (a[0] != b[0]).nnz == 0
    assert certificate(b)["bound"] == pytest.approx(certificate(a)["bound"])
