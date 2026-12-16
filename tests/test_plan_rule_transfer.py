import pytest
from trace_plan_rules import GROUPS, partition, transfer


@pytest.mark.parametrize("passed", range(5))
def test_first_error(passed):
    parts = partition(1, *(int(i < passed) for i in range(4)))
    assert list(parts.values()) == [int(i == passed) for i in range(5)]
    assert not any(partition(0, 1, 1, 1, 1).values())


def test_gain_is_directional_and_conditional():
    def row(incidence, verified):
        return dict(
            incidence=incidence,
            verified=verified,
            complete=incidence,
            exact=0,
            oriented=incidence,
            full_rule=0,
            **partition(verified, 0, 0, 0, 1),
        )

    data = [
        {"a": row(1, 1), "b": row(0, 0)},
        {"a": row(0, 0), "b": row(1, 1)},
        {"a": row(1, 0), "b": row(1, 1)},
        {"a": row(1, 0), "b": row(0, 0)},
    ]
    got = transfer(data, "a", "b", "all")
    assert [r["metric"] for r in got] == list(GROUPS)
    assert [r["n"] for r in got] == [2, 1, 1, 0]
    assert got[0]["verified_gain"] == got[0]["verified_neither"] == 1
    assert got[0]["bad_kind"] == 1 and got[0]["joint_neither"] == 2
    assert got[1]["verified_loss"] == got[2]["verified_loss"] == 1
