import pytest
from replay_sewn_inventory import levels, paired, restored

SIZES = {"a": 3, "b": 4}
SEAMS = [(("a", 0), ("b", 1), 0)]
EXTRA = [(("a", 1), ("b", 2), 0)]


def test_signed_then_inventory():
    old, common, full = restored(SIZES, SEAMS, [0], EXTRA)
    assert old[1] == SEAMS and common[1][0][2] == 1
    assert levels(old, common)["sewn_order"] and not levels(old, common)["oriented"]
    assert not levels(common, full)["incidence"]
    assert levels(full, full)["exact"]


@pytest.mark.parametrize("bad", [[1], [-1], [0, 0]])
def test_reversal_list(bad):
    with pytest.raises(ValueError, match="reversal"):
        restored(SIZES, SEAMS, bad, [])


def test_reused_edges():
    with pytest.raises(ValueError, match="Repeated"):
        restored(SIZES, SEAMS, [], SEAMS)


def test_paired_turnover():
    assert paired([1, 0, 1], [1, 1, 0]) == {
        "before": 2,
        "after": 2,
        "lost": 1,
        "gained": 1,
    }
