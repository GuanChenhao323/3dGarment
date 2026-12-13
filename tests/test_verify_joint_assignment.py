from verify_joint_assignment import SLOTS, owners


def test_shared_and_rejected_streams():
    assert SLOTS == {"prefix": "original", "sum": "separate", "mean": "joint"}
    use, plans = owners({"original": [1], "separate": [2], "joint": [2]})
    assert use == {"prefix": "prefix", "sum": "sum", "mean": "sum"}
    assert plans == {"prefix": [1], "sum": [2]}
    seq, plans = owners(dict.fromkeys(SLOTS.values()))
    assert set(seq.values()) == {"prefix"} and plans == {"prefix": None}
