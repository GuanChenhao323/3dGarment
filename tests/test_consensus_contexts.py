import pytest
from consensus_contexts import aggregate, agree


def test_agreement_requires_both_address_and_orientation():
    row = {
        "rank": 1,
        "predicted": 4,
        "status": "ok",
        "same": False,
        "pairs": [[0, 1, 0], [1, 2, 1], [2, 3, 0], [3, 4, 1]],
        "audit": [[0, 1, 1], [1, 2, 1], [2, 5, 0]],
    }
    assert agree(row)["pairs"] == [[1, 2, 1]]
    counts = aggregate(
        [row, dict(row, same=True), dict(row, status="limit", pairs=[], audit=[])]
    )
    assert (
        counts["used"] == counts["moved"] == counts["swapped"] == counts["designs"] == 1
    )
    assert counts["changed_conflict"] == 2 and counts["changed_unsupported"] == 1
    with pytest.raises(ValueError):
        aggregate([dict(row, audit=[[0, 1, 1], [0, 3, 1]])])
    with pytest.raises(ValueError):
        aggregate([{k: v for k, v in row.items() if k != "audit"}])
