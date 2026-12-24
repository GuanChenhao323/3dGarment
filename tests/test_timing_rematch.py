import pytest

from experiments.structure.timing_rematch import (
    BINARY,
    MEANS,
    STAGES,
    reason,
    src,
    summarize,
)


def test_failure_order():
    row = dict.fromkeys(STAGES, 1)
    assert reason({**row, "signed_joint": 1}) == "pass"
    for k in reversed(STAGES):
        row[k] = 0
        assert reason({**row, "signed_joint": 0}) == k
    with pytest.raises(ValueError):
        reason({**row, "signed_joint": 1})


def test_turnover():
    ok = dict.fromkeys((*BINARY, *MEANS), 1)
    bad = {**ok, "full_rule": 0, "signed_joint": 0}
    a = {k: ok for k in src.ARMS}
    totals, pairs = summarize([{**a, "full": bad}, {**a, "late": bad}], {"n": 2})
    x = next(r for r in pairs if r["a"] == "full" and r["b"] == "late")
    assert x["signed_joint_gain"] == x["signed_joint_loss"] == 1
    assert totals[-1]["first_full_rule"] == totals[-1]["signed_joint"] == 1
