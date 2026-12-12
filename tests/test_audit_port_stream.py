from audit_port_stream import REASONS, bucket, reason, transition


def test_failure_stages():
    keys = ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified")
    for i, c in enumerate(REASONS):
        assert reason({k: int(j < i) for j, k in enumerate(keys)}) == c


def test_transitions():
    assert transition(0, 1) == "lost"
    assert transition(1, 0) == "gained"
    good = dict.fromkeys(
        ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified"), 1
    )
    rows = [
        {"ports": {"program": good}, "prefix": {"program": {**good, "verified": 0}}}
    ]
    r = bucket(rows, "prefix")
    assert r["gained"] == r["ports_verified"] == r["control_checker"] == 1
    assert not r["lost"]
