import pytest
from grade_spatial_ratio import requests


def test_frozen_donor_and_matches():
    a, b = ["a", 0], ["b", 1]
    g = {"stitches": [[a, b, False]]}
    t = [["gather", b, a, 2.0]]
    p = {"late": [["gather", 1, 2.0]], "new": [["gather", 1, 1.25]]}
    (r,) = requests(g, p, t, [[500, 10]])
    assert r["role"] == 1 and r["subset"] == "other"
    assert r["late"] == {"error_um": 0, "hit": 1}
    assert r["new"]["error_um"] == 3000
    p["new"][0][1] = 0
    with pytest.raises(ValueError):
        requests(g, p, t, [[500, 10]])
    p["late"][0][1] = 0
    (r,) = requests(g, p, t, [[500, 10]])
    assert r["role"] == 0 and "new" not in r
