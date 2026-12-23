import pytest
from audit_ordered_instructions import annotated

from experiments.structure import grade_bank_readout as g

t = g.test


def test_reversed_donor_and_distinct_interventions():
    truth = ("gather", True, 1.5, 150.0)
    med = {3: 1.2, 4: 1.7}
    values = {3: [1.2, 1.5], 4: [1.5, 1.7]}
    z = t.permitted(truth, 1, (3, med), values)
    assert set(z) == {"shape", "kind", "roles", "both"}
    assert z["both"] == (4, 1.5)
    z = t.permitted(truth, 1, (4, med), values)
    assert "direction" in z and z["values"] == (4, 1.5) and "fixed" not in z
    assert t.nearest([1, 4], 5) == 4 and t.nearest([1, 4], 0) == 1


def test_self_seam_and_free_edge():
    x = ("line", "p", 1, 0, 0)
    free = ("line", "", 0, 0, 0)
    y = ("line", "p", -1, 0, 0)
    lookup = t.cap.index([("p", (x, free, y))], False)
    k = ("p", "p", 1, 0)
    link = (("z", 0), ("z", 2), 0)
    obj = annotated(({"z": 3}, [link]), ops=[["gather", 0, 1.5]])
    for j, (u, flag, v) in obj[1].items():
        obj[1][j] = (u, flag, (*v[:3], 150.0))
    scores, _ = t.audit(obj, lookup, {k: (3, {3: 1.2})}, {k: {3: [1.2, 1.5]}})
    assert (
        scores["direction"] == 1
        and scores["fixed"] == 0
        and g.categories(scores) == "amount_only"
    )
    with pytest.raises(ValueError):
        t.check({**scores, "shape": 0})


def test_unknown_is_not_impossibility():
    assert g.combine([0, 0, -1]) == -1 and g.combine([0, -1, 1]) == 1
    assert g.categories(dict.fromkeys(t.LEVEL, -1)) == "unresolved"


def test_relaxations_are_supersets():
    z = dict.fromkeys(t.LEVEL, 1)
    z.update(fixed=0, direction=0, values=0)
    t.check(z)
    assert g.categories(z) == "role_only"
    with pytest.raises(ValueError):
        t.check({**z, "both": 0})
