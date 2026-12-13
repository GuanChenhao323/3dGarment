from verify_order_replays import transitions


def test_rematching_cannot_count_as_repair():
    a = {"new": 0, "intact": 1, "win": 0, "loss": 1}
    b = {"missing": 1, "intact": 1, "win": 1, "loss": 0}
    assert transitions(a, b) == {
        "same": 3,
        "added": 1,
        "removed": 1,
        "repaired": 1,
        "introduced": 1,
        "bad_both": 1,
        "added_bad": 0,
        "removed_bad": 1,
    }
