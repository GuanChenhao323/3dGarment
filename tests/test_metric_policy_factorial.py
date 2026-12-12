import metric_policy_factorial as m


def test_symmetric_policy():
    a = ["ease", 1, 0.1]
    b = ["gather", 0, 1.4]
    r = {"program": [a, b], "measured": [b, a], "lengths": [[100, 80], [100, 100]]}
    out = m.proposals(r)
    assert out["program"] == out["program_raw"] == [0, b]
    assert out["measured"] == out["geometry_raw"] == [b, 0]
    assert out["equal"] == out["equal_raw"] == [0, 0]
    assert r["program"][0] == a


def test_all_six_limits():
    d = {"status": "limit", "rank": 1}
    rows = m.summarize([m.decode(1, d, d, d)])
    assert len(rows) == 6 and all(r["generation_rejected"] == 1 for r in rows)
