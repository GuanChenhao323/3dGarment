import pytest

from experiments.structure.audit_layout_exchange import verify
from experiments.structure.exchange_stats import METRICS


def test_reciprocal():
    rows = {}
    # The very same geometry and command pair may match one reference but miss another.
    for i in (1, 2):
        path = []
        for j in range(4):
            v = dict.fromkeys(METRICS, 0)
            v.update(
                valid=1,
                complete=1,
                verified=int(i == 1),
                full_rule=1,
                self_pass=int((j == 1 and i == 1) or (j == 2 and i == 2)),
            )
            v["joint"] = v["verified"] * v["self_pass"]
            path.append(v)
        rows[i] = {"peers": [1, 2], "paths": [path], "repeated": True, "varying": True}
    counts = verify(rows)
    assert counts["pairs"] == 2
    assert counts[1, "joint"] == 1 and counts[2, "joint"] == 0
    rows[2]["paths"][0][2]["self_pass"] = 0
    with pytest.raises(ValueError, match="Drawing changed"):
        verify(rows)
