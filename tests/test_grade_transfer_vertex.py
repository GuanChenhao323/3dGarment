import pytest
from grade_transfer_vertex import FIELDS, METHODS, RAW, RULES, scores, sequence


def test_exact_graph_can_fail_at_rematch():
    v = dict.fromkeys(FIELDS, 0)
    v.update(complete=1, directed=1, cut_directed=1)
    assert list(sequence(1, v).values()) == [1, 1, 1, 1, 0, 0]
    assert sum(sequence(0, v).values()) == 0
    v["exact_verified"] = 1
    with pytest.raises(ValueError, match="structure"):
        sequence(1, v)


def test_rejected_design_contributes_zero():
    r = {"rank": 1, "unseen": 0, "exact": dict.fromkeys(METHODS, 0), "checks": {}}
    failed = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
    for m in METHODS:
        r["checks"][m] = {"raw": dict.fromkeys(RAW, 0), **dict.fromkeys(RULES, failed)}
    table = scores([r])
    assert len(table) == 18
    assert all(
        t["n"] == t["generation_rejected"] == 1
        and t["cd_um"] == ""
        and t["exact_verified"] == 0
        for t in table
    )


def test_method_keys_allow_permutations_but_reject_missing_or_duplicate_entries():
    from grade_transfer_vertex import TRAIN, same_methods

    assert same_methods(TRAIN, METHODS)
    assert same_methods(METHODS[::-1], METHODS)
    assert not same_methods(TRAIN[:-1], METHODS)
    assert not same_methods((TRAIN[0], TRAIN[0], TRAIN[1]), METHODS)
    assert not same_methods(("a", "a"), ("a", "a"))
