import itertools

import pytest

from experiments.structure.verification_paths import reason, summary, tables


def row(code, complete=(1, 1), backup=(0, 0)):
    return {
        "path": {key: list(code) for key in ("verified", "strict", "t2")},
        "complete": list(complete),
        "backup": backup,
        "unseen": False,
        "delta": [0, 0],
    }


def test_reasons_change_only_losing_reader():
    assert reason(row([0, 1, 0, 1])) == "reader"
    assert reason(row([1, 0, 1, 0])) == "reader"
    assert reason(row([0, 0, 1, 1], (0, 1))) == "incomplete"
    assert reason(row([1, 1, 0, 0], backup=(0, 1))) == "raw_or_equal"
    assert reason(row([1, 1, 0, 0])) == "neither"
    with pytest.raises(ValueError):
        reason(row([0, 1, 0, 1], (0, 1)))
    with pytest.raises(ValueError):
        reason(row([1, 0, 0, 1]))


def test_partition_and_union():
    rows = [row(z) for z in itertools.product((0, 1), repeat=4)]
    s = summary(rows, "verified")
    assert (s["G"], s["CE"], s["GCPE"]) == (8, 12, 15)
    assert s["both_gain"] == s["both_loss"] == 1
    assert s["e_gain"] == s["c_loss"] == 4
    data = tables(rows)
    assert sum(r["n"] for r in data["verification_discord.csv"]) == 8
    assert sum(r["n"] for r in data["verification_paths.csv"]) == 48
