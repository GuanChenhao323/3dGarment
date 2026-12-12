from audit_training_contexts import audit, oriented


def test_directional_differences_and_missing():
    assert [oriented(i, 1) for i in range(5)] == [0, 2, 1, 4, 3]
    row = {
        "status": "ok",
        "same": False,
        "pairs": [[0, 3, 1], [1, 2, 0], [2, 1, 1], [3, 0, 0]],
        "audit": [[0, 3, 1], [1, 0, 1], [3, 2, 0]],
    }
    d = audit(row, [(3, 0.1), (4, 0.1), (4, 0.2), (0, 0)])
    assert d[0, "accepted"] == d[0, "moved"] == d[0, "reversed"] == 1
    assert d[4, "amount_diff"] == d[4, "unsupported"] == d[3, "role_diff"] == 1
