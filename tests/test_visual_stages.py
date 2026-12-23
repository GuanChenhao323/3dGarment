from audit_ordered_instructions import annotated

from experiments.structure import visual_stages as s


def test_selection_priority_and_categories():
    z = {k: dict.fromkeys(s.FAIL, 0) for k in s.ORDER}
    z[s.REF].update(graph=1, exact=1)
    z["cells", "vision"] = dict.fromkeys(s.FAIL, 1)
    assert s.pick(z, "exact") == s.REF
    assert s.pick(z, "kind") == ("cells", "vision")
    assert s.classify(z) == {
        "stage": "kind",
        "category": "joint",
        "only_one": 0,
        "no_diagonal": 1,
    }
    z["mean", "cells"] = dict.fromkeys(s.FAIL, 1)
    assert s.classify(z)["category"] == "reader"
    z["vision", "mean"] = dict.fromkeys(s.FAIL, 1)
    assert s.classify(z)["category"] == "either"
    z[s.REF] = dict.fromkeys(s.FAIL, 1)
    assert s.classify(z) is None


def test_mask_preserves_roles_and_donor_side():
    a, b = ("a", 0), ("b", 1)
    obj = {"a": 3, "b": 4}, [(a, b, 0)]
    g = annotated(obj, ops=[["gather", 0, 1.5]])
    for edge, (peer, f, (kind, side, t, _)) in g[1].items():
        g[1][edge] = (peer, f, (kind, side, t, 200.0))
    target = s.targets(g)
    assert s.error(s.evaluate(obj, [["gather", 0, 1.25]], target)) == "gather_only"
    assert s.error(s.evaluate(obj, [["gather", 1, 1.5]], target)) == "earlier"
    assert s.error(s.evaluate(obj, [["ease", 0, 0.1]], target)) == "earlier"
    assert s.error(s.evaluate(obj, [["gather", 0, 1.5]], target)) == "success"
    assert g[1][a][2][3] == 200.0
