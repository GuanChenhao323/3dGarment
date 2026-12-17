from marginal_grade import metrics


def test_absent_target_bins_and_invalid_medians():
    base = [0, 2, 0]
    z = metrics([0, 1, 0], (1, 5), base, 4)
    assert z["l1"] == z["odd"] == z["invalid"] == 1
    assert not z["hit"]
    s = metrics([0, 0, 1], (2,), base, 4)
    assert (
        s["hit"] and not s["invalid"] and s["diff_panels"] and not s["diff_endpoints"]
    )
    assert metrics([0, 0, 0], (1, 1), base, 4)["invalid_size"]
