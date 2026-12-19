from orbit_replay import MODES, change, discrepancy


def test_separate_replacements():
    x = ["gather", 0, 1.1]
    side = ["gather", 1, 1.22]
    amount = ["gather", 0, 1.22]
    kind = ["ease", 1, 0.02]

    def outputs(y):
        return [change(x, y, m) for m in MODES]

    assert outputs(0) == [x, 0, x, x, 0]
    assert outputs(kind) == [x, kind, x, x, kind]
    assert outputs(side) == [x, x, ["gather", 1, 1.1], x, side]
    assert outputs(amount) == [x, x, x, amount, amount]
    assert change(0, side, "type") == side


def test_first_mismatch():
    assert discrepancy({}) == "type"
    assert discrepancy({"kind": 1}) == "side"
    assert discrepancy({"kind": 1, "side": 1, "three": 0}) == "amount"
    assert discrepancy({"kind": 1, "side": 1, "three": 1}) == "within"
