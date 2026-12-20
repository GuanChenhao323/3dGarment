from experiments.structure.evaluate_positions import changes, decision


def test_insert_remove_and_extend():
    r = changes({"p": [0, 2, 1], "q": [3]}, {"p": [2, 0, 2], "q": [3]})
    assert (
        r["changed"] == r["panels"] == r["closed"] == r["opened"] == r["new_site"] == 1
    )
    assert (r["added"], r["removed"]) == (3, 2)


def test_role_improvement_over_both_controls():
    s = {
        ("all", k): {"exact": 5, "both": 3}
        for k in ("source", "roles", "partners", "shuffled")
    }
    s["all", "roles"]["exact"] = 10
    assert decision(s) == {"role_gain": 1, "partners_gain": 0}
    s["all", "shuffled"]["both"] = 4
    assert not decision(s)["role_gain"]
