import csv
from pathlib import Path

import pytest
from raw_request_execution import choose, gains


def test_priority_and_missing_candidate():
    a, b = ("a", 0), ("b", 1)
    base = [["gather", a, b, 1.3], ["gather", a, b, 1.31]]
    target = ("gather", a, 1.31, 100)
    assert choose((a, b), base, (131, 100), target, a) == (base[0], "original")
    assert choose((a, b), base, (100, 105), ("ease", b, 0.05, 100), b)[1] == "ease"
    assert (
        choose((a, b), base, (100, 100), ("seam_equal", b, None, 100), b)[1]
        == "seam_equal"
    )
    with pytest.raises(ValueError):
        choose((a, b), base, None, ("ease", b, 0.05, 100), b)


def test_complete_required():
    row = {"complete": 1, "events": [[0, "ease", 1, [1, 2, 2, 3, 2, 3, 3, 1]]]}
    assert gains(row) == ["aligned"]
    assert not gains({**row, "complete": 0})


def test_totals():
    with Path("reports/raw_request_execution.csv").open(newline="") as f:
        z = {
            (r.pop("arm"), r.pop("scope")): {k: int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        }
    assert len(z) == 4
    for k, n in (("aligned", 5), ("rotated", 2)):
        a, b = z[k, "new"], z[k, "exclusive"]
        assert a["n"] == n == b["n"] + 1
        for x in (a, b):
            assert x["numeric_joint"] + x["plain_only_joint"] == x["joint"]
            assert x["fixed_joint"] <= x["joint"] <= min(x["verified"], x["own"])
            assert x["verified"] <= min(x["n"] - x["excluded"], x["stable"], x["t2"])
            assert x["numeric_joint"] <= x["numeric"] <= x["n"]
            assert x["plain_only_joint"] <= x["plain"] <= x["n"]
        assert all(0 <= a[v] - b[v] <= 1 for v in a)
    assert z["aligned", "exclusive"]["numeric_joint"] == 3
