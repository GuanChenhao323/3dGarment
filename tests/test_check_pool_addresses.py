import pytest
from check_pool_addresses import breakdown, score


def test_joint_and_isolated():
    assert breakdown(0, [], [4.0])["coupled"] == 1
    assert breakdown(0, [0], [7.0, 3.0])["over"] == 1
    assert breakdown(1, [], [3.0])["all_pass"] == 1
    with pytest.raises(ValueError):
        breakdown(1, [0], [4.0])
    with pytest.raises(ValueError):
        breakdown(0, [], [2.0])


def test_rejection():
    assert not any(
        score({"status": "generation_rejected"}, None, None, None, None).values()
    )
