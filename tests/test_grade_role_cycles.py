from experiments.structure.grade_role_cycles import cycles, grade, project, violations


def test_canonical_cycle_ignores_pair_serialization_only():
    a, b = ("a", 1), ("b", 0)

    def example(u, v, flip, donor, ordered):
        d = ({"a": 3, "b": 4}, [(u, v, flip)])
        marks = grade.annotated(d, ops=[["gather", donor, 1.4]])[1]
        return cycles(d, marks, ordered)

    assert example(a, b, 0, 0, False) == example(b, a, 0, 1, False)
    assert example(a, b, 0, 0, True) != example(b, a, 0, 1, True)
    assert example(a, b, 0, 0, False) != example(a, b, 1, 0, False)
    assert example(a, b, 0, 0, False) != example(a, b, 0, 1, False)
    assert project(example(a, b, 0, 0, False)["a"]) == project(
        example(a, b, 0, 1, False)["a"]
    )


def test_absent_required_slots_are_not_ignored():
    d = ({"a": 3}, [(("a", 0), ("a", 2), 0)])
    marks = grade.annotated(d, ops=[0])[1]
    words = set(cycles(d, marks, False).values())
    book = ({"a", "b"}, {project(w) for w in words}, words)
    assert violations(book, d, marks, False) == (1, 1)
