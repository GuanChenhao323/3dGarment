from audit_ordered_instructions import annotated, rings
from audit_seam_menus import optimum


def graph(ops, flag=0):
    return rings(
        annotated(
            ({"a": 2, "b": 2}, [(("a", 0), ("a", 1), flag), (("b", 0), ("b", 1), 0)]),
            ops=ops,
        ),
        True,
    )


def test_charge_self_seam_once_and_reassign_components():
    a = graph([0, ["gather", 1, 1.4]])
    b = graph([["gather", 1, 1.4], ["ease", 0, 0.1]])
    choices = {
        ("a", 0): ({"seam_equal"}, {"seam_equal", "ease"}, 0),
        ("b", 0): ({"gather"}, {"gather"}, 1),
    }
    out = optimum(a, b, choices)
    assert [len(v) for v in out.values()] == [1, 1, 0]
    assert out["vote"][0][4:6] == ["seam_equal", "ease"]
    assert optimum(graph([0, 0], 1), b, choices) is None


def test_parallel_rotation_and_menu():
    data = ({"a": 2, "b": 2}, [(("a", 0), ("b", 0), 0), (("a", 1), ("b", 1), 0)])
    a = rings(annotated(data, ops=[0, 0]), True)
    b = rings(annotated(data, ops=[["ease", 1, 0.1], 0]), True)
    choices = {
        ("a", 0): ({"seam_equal"}, {"seam_equal"}, 3),
        ("a", 1): ({"seam_equal", "ease"}, {"seam_equal", "ease"}, 1),
    }
    assert [len(v) for v in optimum(a, b, choices).values()] == [1, 0, 0]
