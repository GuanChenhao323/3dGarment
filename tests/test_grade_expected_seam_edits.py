from anonymous_pattern import plan
from boundary_bundles import compile_actions

from experiments.structure.grade_expected_seam_edits import measure


def test_named_flips_and_donors():
    left, right = ("a", 0), ("b", 0)
    truth = {(left, right): ("gather", left, 1.5, 100.0)}
    target = ({"a": 3, "b": 3}, [(left, right, 0)])
    for flag in range(4):
        seq = compile_actions(
            {("a",): (1, 0, 0), ("b",): (1, 0, 0), ("a", "b"): ((0, 0, flag),)}
        )
        _, stitches, _ = plan(seq)
        for wrong in (0, 1):
            ops = [["gather", (flag // 2) ^ wrong, 1.5]]
            p = {
                "actions": seq,
                "slots": ["a", "b"],
                "stitches": stitches,
                "operations": ops,
                "mode": ops,
            }
            r = measure(p, target, truth, p)
            assert r["signed_edits"] == 2 * (flag % 2)
            assert r["role_edits"] == 2 * wrong
            assert r["typed_edits"] == 2 * int(bool(wrong or flag % 2))
            assert r["boundary_edits"] == r["address_edits"] == 0
    failed = measure({"failure": "node_limit"}, target, truth, p)
    assert (
        not failed["valid"] and failed["typed_edits"] == 1 and failed["item_loss"] == 7
    )
