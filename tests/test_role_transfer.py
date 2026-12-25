from experiments.structure import role_transfer as m


def test_wrong_direction_is_not_removal():
    r = m.compare("extra_ease", 1, 2, 0, 0)
    assert (
        r["mask"] == "non_gather"
        and r["switched"]
        and not r["removed"]
        and not r["ce_ok"]
    )
    t = m.compare("extra_plain", 2, 0, 0, None)
    assert t["mask"] == "missing" and t["removed"] and t["ce_ok"]
    assert m.compare("useful", 1, 1, 1, 2)["mask"] == "opposite"


def test_labels():
    a, b = ["x", 1], ["y", 3]
    assert m.target(["gather", b, a, 1.2], a, b) == 2
    assert m.target(["ease", b, a, 1.03], a, b) == 0
    assert m.error(1, 2) == "reverse"
    assert m.error(0, 1) == "false"
    assert m.error(2, 0) == "miss"


def test_thresholds():
    extra = {"missing": 9, "n": 73, "removed": 37, "non_gather": 45}
    good = {"ce_ok": 63, "n": 66}
    allrow = {"ce_false": 19, "original_false": 20, "ce_full": 9, "original_full": 9}
    assert m.gate(extra, good, allrow)["advance"]
    assert not m.gate(extra, {**good, "ce_ok": 62}, allrow)["advance"]
    assert not m.gate({**extra, "non_gather": 28}, good, allrow)["advance"]
