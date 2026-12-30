"""Paired gains must not count opposite signs as a net tie."""

from experiments.assembly.check_gravity_zones import compare
from tests.test_gravity_zones import example


def test_both_directions_and_initial_exclusions():
    rows = [
        {"winner": "emitted", "emitted": example(), "procedure": example()}
        for _ in range(7)
    ]
    rows[1]["procedure"] = {"initial": 1}
    rows[2]["procedure"]["base"]["pairs"] = 0
    rows[2]["procedure"]["final"]["converged"] = False
    rows[3]["procedure"] = {"initial": 0, "failure": "numerical"}
    stats = compare(rows)
    assert len(stats) == 32
    (y,) = [r for r in stats if r["group"] == "unverified" and r["metric"] == "primary"]
    assert y["excluded"] == 2 and y["original_only"] == 1 and y["rigid_only"] == 4
    assert y["both"] == y["neither"] == 0
