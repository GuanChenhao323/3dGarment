from experiments.structure import port_drift as m


def test_motion_threshold_and_zero_motion():
    gaps = {("a", "b"): 3, ("a", "c"): 1, ("b", "c"): 0}
    assert not m.risk({"a": 0, "b": 0, "c": 0}, gaps)
    assert m.risk({"a": 1, "b": 2, "c": 0}, gaps) == list(gaps)
    assert not m.risk({"a": 0.5, "b": 0, "c": 0}, gaps)
