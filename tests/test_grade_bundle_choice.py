from anonymous_pattern import plan
from boundary_bundles import compile_actions

from experiments.structure import grade_bundle_choice as g


def test_altered_donor_and_amount():
    tokens = compile_actions(
        {("a",): (1, 0, 0), ("b",): (1, 0, 0), ("a", "b"): ((0, 0, 0),)}
    )
    p = {
        "actions": tokens,
        "slots": ["a", "b"],
        "stitches": plan(tokens)[1],
        "operations": [["gather", 0, 1.25]],
        "mode": [0],
    }
    truth = {(("a", 0), ("b", 0)): ("gather", ("a", 0), 1.25, 200.0)}
    for cmd, kind, side, full in [
        (0, 0, 0, 0),
        (["gather", 1, 1.25], 1, 0, 0),
        (["gather", 0, 1.28], 1, 1, 0),
        (["gather", 0, 1.26], 1, 1, 1),
    ]:
        s = g.check(p, truth, [cmd])
        assert (s["kind"], s["side"], s["full_rule"]) == (kind, side, full)
        assert s["changed"] == 1 and s["roles"] == 1 - side


def test_no_role_regression():
    t = {
        ("all", a): {"full_rule": 1, "three": 20, "kind": 24, "side": 22}
        for a in g.pred.ARMS
    }
    t["all", "joint"].update(full_rule=6, three=21)
    assert g.gate(t)["advance"]
    t["all", "joint"]["side"] = 21
    assert not g.gate(t)["advance"]
