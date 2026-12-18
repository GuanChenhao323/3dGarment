from types import SimpleNamespace

import numpy as np
from boundary_bundles import encode
from plan_contact_swap import contact_change, patches, replace, scorer


def obj(s, extra="C"):
    return {
        "meta": {},
        "panels": [{"name": a, "edges": [1, 2, 3]} for a in ["A", "B", extra]],
        "stitches": [[["A", 0], ["B", 0], 1], [["A", s], [extra, 0], 0]],
    }


def test_contact_positions_survive_or_move():
    host = obj(1)
    for i in [1, 2]:
        donor = obj(i, "D")
        status, (g, v, keep) = replace(host, donor, ("C",), ("D",))
        assert status == "ok" and keep == [0]
        assert g["panels"][:2] == host["panels"][:2]
        assert g["stitches"] == donor["stitches"]
        assert contact_change(encode(host), v, ("C",)) == 2 * (i != 1)
    assert replace(host, obj(0), ("C",), ("C",))[0] == "contact"
    assert replace(host, obj(3), ("C",), ("C",))[0] == "contact"
    assert replace(host, obj(1), ("A",), ("A",))[0] == "budget"


def test_named_edit_budget_and_deletion():
    m = list(patches(set("abcd"), set("cdef")))
    assert len(m) == len(set(m))
    assert (("a", "b"), ("e", "f")) in m
    assert (("a", "c"), ("c", "f")) in m
    assert all(0 < len(a) + len(b) and len(a) <= 2 and len(b) <= 2 for a, b in m)
    assert all(set(a) & set("cd") == set(b) & set("cd") for a, b in m)
    assert replace(obj(1), obj(1, "D"), ("C",), ())[0] == "ok"


def test_score_includes_absence_and_backoff():
    dec = SimpleNamespace(
        keys=[("A",), ("A", "B")],
        vocab=[[[], [1, 0, 0], [0, 1, 0]], [[], [[1, 0, 1]]]],
        offsets=np.array([0, 3, 5]),
    )
    f = scorer(dec, np.array([2, 5, 0, 1, 4]), np.array([0, 1, 4, 4, 2]))
    assert f({("A",): (1, 0, 0), ("A", "B"): ((1, 0, 1),)}).tolist() == [6, -1]
    assert f({("A",): (0, 0, 1), ("X",): (1, 0)}).tolist() == [-2, 0]
