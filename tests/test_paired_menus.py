import numpy as np
from boundary_bundles import compile_actions
from plan_paired_menus import restricted


def test_whole_component_scores_and_tie_break():
    j = {
        ("a",): (1, 0, 0),
        ("b",): (1, 0, 0),
        ("a", "b"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 0),),
    }
    c = {
        ("a",): (1, 0, 0),
        ("c",): (1, 0, 0),
        ("a", "c"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 1),),
    }
    keys = sorted(j.keys() | c.keys())
    v = np.array(
        [
            1 if k == ("d", "d") else -1 if k == ("b",) else 1 if k == ("a", "c") else 0
            for k in keys
        ]
    )
    changed, seq, limit = restricted(j, c, keys, v)
    assert changed == [keys.index(("d", "d"))] and not limit
    assert seq == compile_actions({**j, ("d", "d"): ((0, 1, 1),)})
    v[keys.index(("a", "c"))] += 1
    assert restricted(j, c, keys, v)[1] == compile_actions(c)


def test_budget_causes_fallback_to_best_legal_subset():
    same = {("a",): (1, 1, 0), ("a", "a"): ((0, 1, 1),)}
    j = {**same, ("b",): (0,) * 165}
    c = {**same, ("c",): (0,) * 165}
    keys = sorted(j.keys() | c.keys())
    v = np.array([2 if k == ("c",) else -1 if k == ("b",) else 0 for k in keys])
    change, seq, limit = restricted(j, c, keys, v)
    assert len(change) == 2 and not limit and seq == compile_actions(c)


def test_observed_new_choices_do_not_prove_necessity():
    import pytest
    from grade_paired_menus import access

    for found, unknown in ((0, 0), (0, 1), (1, 0)):
        proof = {"found": found, "unresolved": unknown}
        z = access(0, 0, 0, 1, proof, 3)
        assert z["necessary"] == int(not (found or unknown))
        assert z["outside_hits"] == 1 and z["new_choices"] == 3
    with pytest.raises(ValueError):
        access(0, 0, 1, 0, {"found": 0, "unresolved": 0}, 1)
    assert access(1, 0, 0, 1, None, 1)["necessary"] == 0
