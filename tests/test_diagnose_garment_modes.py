from diagnose_garment_modes import coverage, partition, role_ok


def test_no_consistent_program():
    v = coverage([[False, True, True], [True, False, False]])
    assert v == {
        "seams": 3,
        "whole": 2,
        "local": 3,
        "whole_complete": 0,
        "local_complete": 1,
    }


def test_endpoint_order_and_completeness():
    s = [["a", 0], ["b", 1], 1]
    assert role_ok(["gather", 1, 1.3], s, ["gather", s[1], s[0], 2])
    assert not role_ok(["gather", 0, 2], s, ["gather", s[1], s[0], 2])
    x = {"generation_rejected": 0, "complete": 1}
    assert partition(x, {**x, "complete": 0}) == "only_method"
    assert partition(x, {**x, "generation_rejected": 1}) == "rejected"
