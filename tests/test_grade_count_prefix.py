from experiments.structure.grade_count_prefix import counts, gate, reduce_list, score


def test_self_edges_and_multiplicity():
    data = (
        {"a": 4, "b": 2},
        [(("a", 0), ("a", 1), 1), (("a", 2), ("b", 1), 0), (("b", 0), ("a", 3), 1)],
    )
    assert counts(data, [0, ["ease", 0, 1.05], ["gather", 1, 2]]) == [2, 3, 1, 1, 1]


def test_rejected_correct_prefix_is_not_a_hit():
    c = [2, 1, 1, 0, 0]
    row = score({"code": c, "plan": {"failure": "exhausted"}}, None, None, c)
    assert row["hint5"] == 1 and row["hit5"] == row["valid"] == 0
    other = {**row, "valid": 1, "hint3": 0, "hint5": 0, "real3": 1, "real5": 1}
    assert reduce_list([row, other], 1) == row
    r = reduce_list([row, other], 4)
    assert r["hint5"] == r["real5"] == 1 and r["hit5"] == 0


def test_gate_requires_structural_preservation():
    assert gate(5, 0, 0, 1) and gate(5, 2, 0, 4)
    assert not gate(4, 3, 2, 1) and not gate(5, 1, 1, 4)
    assert not gate(6, 5, -1, 1) and not gate(6, 5, -1, 4)
