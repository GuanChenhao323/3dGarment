import pytest

from experiments.structure import grade_partial_vote as g


def test_all_conditions_are_required():
    def cell():
        return {
            m: {"amount": 10 if m == "joint" else 5, "direction": 20, "cap": 0}
            for m in g.src.ARMS
        }

    a, b = cell(), cell()
    assert g.gate(a, b)
    for m in ("numbers", "marginal", "shift", "structure"):
        a = cell()
        a[m]["amount"] = 10
        assert not g.gate(a, b)
    for m, k, v in (
        ("joint", "amount", 9),
        ("joint", "direction", 19),
        ("numbers", "cap", 1),
    ):
        a = cell()
        a[m][k] = v
        assert not g.gate(a, b)
    b["joint"]["amount"] = 4
    assert not g.gate(cell(), b)


def test_actions_must_have_training_support_and_obey_fixed_roles():
    plan = {"stitches": [[["a", 1], ["b", 2], 0]], "operations": [0]}
    key, _, rev = next(g.src.ordered(plan["stitches"]))
    cmd = ["gather", 1, 1.2]
    values = {key: {0: [0.0], g.src.model.image.role(cmd, rev): [1.2]}}
    g.check_commands(plan, [cmd], values, False)
    with pytest.raises(ValueError, match="Changed fixed"):
        g.check_commands(plan, [cmd], values, True)
    with pytest.raises(ValueError, match="Unsupported"):
        g.check_commands(plan, [["gather", 1, 1.1]], values, False)
    with pytest.raises(ValueError, match="Truncated"):
        g.check_commands(plan, [], values, False)
