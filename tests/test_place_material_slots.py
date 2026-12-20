from audit_ordered_instructions import annotated

from experiments.structure import place_material_slots as m


def test_upper_must_combine():
    shape = ({"a": 3, "b": 2}, [(("a", 0), ("b", 1), 0), (("a", 2), ("b", 0), 1)])
    target = annotated(
        shape,
        truth={
            (("a", 0), ("b", 1)): ("gather", ("a", 0), 1.2, 100),
            (("a", 2), ("b", 0)): ("ease", ("b", 0), 0.04, 150),
        },
    )
    bad = [["gather", 0, 1.7], ["ease", 1, 0.09]]
    pool = {
        "default": bad,
        "assigned": bad,
        "ordinal": [["gather", 0, 1.2], bad[1]],
        "0": [bad[0], ["ease", 1, 0.04]],
    }
    assert m.upper(shape, target, pool) == dict(
        zip(m.LIMITS, (0, 0, 0, 1), strict=True)
    )
    pool["1"] = pool["ordinal"]
    assert m.upper(shape, target, pool) == dict(
        zip(m.LIMITS, (0, 0, 1, 1), strict=True)
    )


def test_context_can_relocate():
    g = {
        "panels": [{"name": k, "edges": [None, None]} for k in ("a", "b")],
        "stitches": [[["a", 0], ["b", 0], 0], [["a", 1], ["b", 1], 0]],
    }
    x = ["ease", 0, 0.05]
    y = ["ease", 0, 0.03]
    r = {m: {"ops": [x, x]} for m in ("ordinal", "select", "port", "free", "frequency")}
    r["adaptive"] = {"ops": [y, x], "slots": [["ease", 0.03]], "binding": [0, -1]}
    out = m.propose(g, r, {"context": lambda x: [1, 1], "local": lambda x: [0, 0]})
    assert out["commands"] == {"context": [y, y], "local": [x, x], "restricted": [y, x]}
