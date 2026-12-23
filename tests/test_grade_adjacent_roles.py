import pytest

from experiments.structure import grade_adjacent_roles as s


def test_layout_takes_one_witness_and_no_backfill():
    proofs = [dict.fromkeys(s.src.ARMS, z) for z in (0, 3, 4)]
    outputs = [{"roles": {key: [0] for key in s.src.ARMS}} for _ in proofs]
    outputs[1]["roles"]["adjacent"] = [2]
    z = s.summarize(proofs, [0, 1], outputs)
    assert z["adjacent"] == {
        "exact": 1,
        "kind": 1,
        "direction": 1,
        "amount": 0,
        "changed": 1,
    }
    assert not z["original"]["changed"]
    assert not any(s.summarize(proofs, [], outputs)["adjacent"].values())


def test_address_and_numerical_restriction():
    plan = {"stitches": [[["a", 0], ["b", 1], 0], [["a", 2], ["b", 0], 1]]}
    assert s.addresses(plan) == [("a", "b", 1, 0), ("a", "b", 2, 1)]
    with pytest.raises(ValueError, match="Missing"):
        s.evaluate(plan, {}, None, None, None)
    with pytest.raises(KeyError):
        s.src.emit([("a", "b", 1, 0)], [3], {("a", "b", 1, 0): (0, {0: 0})})


def test_gate_requires_transfer_and_both_first_outputs():
    full = {
        t: {m: {"kind": 100, "direction": 80, "amount": 40} for m in s.src.ARMS}
        for t in s.SETS
    }
    f = full["flat_first"]
    f["adjacent"]["kind"] += 5
    assert s.gate(full) == {"types": 1, "preserved": 1, "image": 1, "draw": 0}
    f["adjacent"]["amount"] += 3
    assert s.gate(full)["draw"]
    full["star_first"]["adjacent"]["direction"] -= 1
    assert not s.gate(full)["draw"]
    f["size"]["kind"] += 5
    f["structure"]["kind"] += 5
    assert not s.gate(full)["types"] and not s.gate(full)["image"]
