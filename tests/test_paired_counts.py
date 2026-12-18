from plan_paired_counts import PAIRS, named, reuse


def test_reuse_requires_both_constraints():
    target = [1, 2]
    a = {"joint": [1, 0], "1": [0, 2]}
    assert reuse(0, 1, target, a) is None
    a["1"] = [1, 2]
    assert reuse(0, 1, target, a) == "1"
    a = {"joint": [0, 3], "0": [1, 2], "1": [1, 2]}
    assert reuse(0, 1, target, a) == "0"
    assert reuse(0, 1, target, {"joint": target}) == "joint"
    assert len(PAIRS) == 496 == len(set(PAIRS))


def test_signature_ignores_indices_and_flips_but_keeps_multiplicity():
    a = {("b",): (1, 1, 1), ("a",): (), ("b", "b"): ((0, 2, 0),)}
    b = {("b",): (1, 1, 0), ("b", "b"): ((0, 1, 1),)}
    assert named(a) == named(b)
    assert named(a) != named({**b, ("b", "b"): ((0, 1, 1), (2, 3, 1))})


def test_two_condition_gain_and_protection():
    from audit_paired_counts import analyze

    r = {
        "base": {"incidence": 0, "exact": 0},
        "single": [],
        "singles": [0] * 32,
        "together": {"incidence": 1, "exact": 0},
        "ambiguity": {"target_menu": 1, "panels": 1, "incidence_changes": 0},
        "original": [0] * 32,
        "answers": [0, 1, 1] + [0] * 29,
        "results": [["joint", 1, 0, 0, 0] for _ in PAIRS],
        "new": {"0": {}, "31": {}},
    }
    r["results"][0] = [None, 1, 1, 0, 0]
    r["results"][31] = [None, 1, 1, 1, 1]
    a = analyze(r)
    assert a["added"] == a["seam"] == a["mixed"] == a["local"] == 1
    assert a["two_changes"] == a["protected"] == a["exact_pair"] == 1
    assert a["panel"] == a["across"] == a["all_only"] == 0
