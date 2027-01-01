from experiments.structure.grade_cycle_amounts import decision, grade, upper


def test_list_upper_uses_one_vector_per_bundle():
    a, b = ("a", 0), ("a", 1)
    x, y = ("b", 0), ("b", 1)
    data = ({"a": 3, "b": 3}, [(a, x, 1), (b, y, 0)])
    ops = [["gather", 0, 1.5], ["ease", 0, 0.08]]
    marks = grade.annotated(data, ops=ops)
    truth = (
        marks[0],
        {k: (mate, flag, (*op[:3], 150.0)) for k, (mate, flag, op) in marks[1].items()},
    )
    target = grade.rings(truth, True)
    record = {"positions": [0, 1], "rows": [0, 1], "list": [[1.5, 0.01], [1.7, 0.08]]}
    assert upper(data, [record], ops, target) == 0
    record["list"][0][1] = 0.08
    assert upper(data, [record], ops, target) == 1


def test_vote_gate_needs_positive_shift_effect():
    table = {
        (g, "counts", k): {"full": 10}
        for k in ("median", "vote", "shift")
        for g in ("all", "unseen")
    }
    table["all", "counts", "vote"]["full"] = 15
    baseline = {"all": 10, "unseen": 10}
    assert decision(table, baseline)["advance"]
    table["all", "counts", "shift"]["full"] = 15
    assert not decision(table, baseline)["advance"]
