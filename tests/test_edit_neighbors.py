from types import SimpleNamespace

import pytest
from edit_neighbors import ARMS, commands, measures, tables
from solve_local_seam_graph import residual


def test_unrounded_other_ratios_keep_addresses_and_zero_errors():
    values = [90.0, 122.037891, 105.0, 100.0, 80.0, 80.0]
    p = SimpleNamespace(
        edge=lambda k: SimpleNamespace(length=lambda: values[k[1]]),
        stitches=[SimpleNamespace(a=("p", i + 1), b=("p", i)) for i in (0, 2, 4)],
    )
    cmd = commands(p, ("p", 2), ("p", 3))
    assert len(cmd["single"]) == 1
    first, target, last = cmd["proportional"]
    assert first[1] == ("p", 1) and first[3] == values[1] / 90
    assert last[3] == 1.0
    assert max(residual(p, t) for t in (first, last)) < 1e-10
    assert cmd["single"] == [target] and target[3] == 1.05 * 1.05
    with pytest.raises(ValueError):
        commands(p, ("p", 0), ("p", 5))


def test_harm_is_not_a_count_of_designs():
    v = {"hit": 1, "full": 0, "harmed": 3, "failed": 0, "same": 1, "cut_fail": 0}
    row = {
        "status": "stable",
        "fresh": 1,
        "correct": 1,
        "complete": 1,
        "methods": {k: v.copy() for k in ARMS},
    }
    row["methods"]["read"].update(harmed=0, full=1)
    z = measures(row, "single")
    assert z["affected"] == 1 and z["harmed"] == 3 and z["clean"] == 0
    data = tables([row, {"status": "unmatched"}], True)
    p = {
        r["metric"]: r["delta_ppm"]
        for r in data["pairs.csv"]
        if r["control"] == "single"
    }
    assert p["stable_full"] == 1000000 and p["coverage_full"] == 500000
    assert p["stable_harmed"] == -3000000 and p["stable_affected"] == -1000000
