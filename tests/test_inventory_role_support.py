from collections import Counter
from math import sqrt

import pytest
from audit_ordered_instructions import annotated
from grade_inventory_plans import gate
from inventory_role_support import overlap, transport
from plot_contour_audit import read


def test_transport_with_extra_free_edges_and_reversed_seam():
    ref = ({"x": 3, "y": 4}, [(("x", 1), ("y", 1), 1), (("y", 2), ("y", 3), 0)])
    data = ({"a": 4, "b": 6}, [(("b", 3), ("a", 3), 1), (("b", 4), ("b", 1), 0)])
    labels = {
        (("x", 1), ("y", 1)): ("gather", ("x", 1), 1.3, 200),
        (("y", 2), ("y", 3)): ("seam_equal", ("y", 2), None, 50),
    }
    truth = annotated(ref, truth=labels)
    ops, tokens = transport(data, truth)
    assert ops == [["gather", 1, 1.3], 0] and len(tokens) == 2
    broken = (data[0], [(("b", 3), ("a", 3), 0), data[1][1]])
    with pytest.raises(ValueError):
        transport(broken, truth)
    assert overlap([1, 1, 2], Counter([1, 2])) == pytest.approx(2 / sqrt(6))


def test_aggregate_inventories():
    structural = {(r["subset"], r["method"]): r for r in read("ordered_drawings")}
    for r in read("inventory_generation"):
        assert r["graph"] == structural[r["subset"], r["method"]][r["level"]]
        assert int(r["inventory"]) - int(r["graph"]) == int(r["wiring"])
    for r in read("inventory_capacity"):
        assert (
            int(r["identical"])
            <= int(r["one"])
            <= int(r["two"])
            <= int(r["complete"])
            <= int(r["n"])
        )


def test_selectors_and_verification():
    idx = {(r["subset"], r["method"]): r for r in read("inventory_plans")}
    for r in read("inventory_pairs"):
        assert (
            int(idx[r["subset"], "anonymous"][r["metric"]])
            - int(idx[r["subset"], r["control"]][r["metric"]])
            == int(r["delta"])
            == int(r["gain"]) - int(r["loss"])
        )
    for r in read("inventory_roles"):
        t = idx[r["subset"], "any"]
        assert all(t[k] == r[k] for k in ("oriented", "kind", "donor", "full"))
        assert int(r["feasible"]) - int(r["attainable_miss"]) <= int(t["donor"])
        assert int(r["attainable_miss"]) == sum(
            int(r[f]) for f in ("all_legal", "some_legal", "none_legal")
        )
    vals = {
        k: {f: int(v[f]) for f in ("full", "exact", "oriented")} for k, v in idx.items()
    }
    for r in read("inventory_gate"):
        assert {k: str(v) for k, v in gate(vals, r["method"]).items()} == r
