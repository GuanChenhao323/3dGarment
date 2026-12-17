from audit_amount_selector import status


def test_only_the_reference_donor_can_match():
    a, b = ("A", 0), ("B", 0)
    s = [("x", 0), ("y", 0), 0]
    truth = {(a, b): ("gather", b, 1.5, 150)}
    link = {"source": "gt_match", "gt": [a, b]}
    z = [1.4, 1.5, 1.52, 1.55]
    assert status(truth, ["gather", s[1], s[0], 1.4], link, s, z) == [0, 1, 1, 0]
    assert status(truth, ["gather", s[0], s[1], 1.4], link, s, z) == []
    assert status(truth, ["ease", s[1], s[0], 0.03], link, s, z) == []
    assert status(truth, [], {"source": "unmatched"}, s, z) is None


def test_ease_tolerance_uses_interval_upper_end():
    a, b = ("A", 0), ("B", 0)
    s = [("x", 0), ("y", 0), 0]
    truth = {(a, b): ("ease", a, 0.1, 110)}
    link = {"source": "gt_match", "gt": [a, b]}
    assert status(
        truth, ["ease", s[0], s[1], 0.1], link, s, [0.06, 0.08, 0.12, 0.14]
    ) == [0, 1, 1, 0]
