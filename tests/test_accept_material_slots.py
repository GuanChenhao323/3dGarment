import numpy as np

from experiments.structure import accept_material_slots as gate


def test_select_fallback_respects_donor():
    a = ["ease", 1, 0.05]
    b = ["ease", 0, 0.05]
    r = {
        "adaptive": {
            "ops": [a, a, b, 0],
            "slots": [["ease", 0.05]],
            "binding": [0, 0, 0, -1],
        },
        "select": {"ops": [0, b, b, 0]},
        "ordinal": {"ops": [a, 0, a, 0]},
        "port": {"ops": [0, ["ease", 1, 0.06], 0, 0]},
    }
    old = gate.defaults(r)
    assert old == [a, ["ease", 1, 0.06], b, 0]
    assert list(gate.variants(r["adaptive"], old)) == [old, [a, a, b, 0]]
    assert gate.assignments(r["adaptive"]) == {
        "group": [[0, 1, 2]],
        "stitch": [[0], [1], [2]],
    }


def test_activation_direction():
    x = np.array([[2, 0], [2, 1], [2, 0], [2, 1]])
    model = gate.fit(x, [-1, 1, -1, 1])
    assert gate.apply(model, x[0]) < 0 and gate.apply(model, x[1]) > 0
    assert gate.apply(gate.fit(x, [0, 0, 0, 0]), x[1]) == 0
