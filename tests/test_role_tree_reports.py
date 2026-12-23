"""Reconcile the role hierarchy, its two controls and all confusion totals."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_reader_results():
    rows = read("role_tree")
    data = {(r["subset"], r["layout"], r["method"]): r for r in rows}
    generated = {
        (r["subset"], r["layout"]): r
        for r in read("adjacent_roles")
        if r["method"] == "adjacent"
    }
    given = cells("supplied_roles")
    assert len(rows) == len(data) == 63
    for (tag, p, m), v in data.items():
        old = (
            given[tag, "adjacent"] if p == "supplied" else generated[tag, p + "_first"]
        )
        assert v["n"] == old["n"]
        for k in ("kind", "direction", "amount"):
            if m == "direct":
                assert v[k] == old[k]
                if p == "supplied":
                    assert v["anon_" + k] == old["anon_" + k]
            if p != "supplied":
                assert v[k] == v["anon_" + k]
            assert int(v["anon_" + k]) >= int(v[k])
        assert int(v["n"]) >= int(v["kind"]) >= int(v["direction"]) >= int(v["amount"])
        assert data[tag, p, "type"]["kind"] == data[tag, p, "tree"]["kind"]
    changes = read("role_tree_pairs")
    assert (
        len(changes)
        == len({(r["layout"], r["subset"], r["control"], r["metric"]) for r in changes})
        == 162
    )
    for r in changes:
        a, b = [
            int(data[r["subset"], r["layout"], m][r["metric"]])
            for m in ("tree", r["control"])
        ]
        assert a - b == int(r["gain"]) - int(r["loss"])
        if r["control"] == "type" and r["metric"] == "kind":
            assert r["gain"] == r["loss"] == "0"


def test_confusion():
    prior = {
        (r["subset"], r["truth"]): r
        for r in read("supplied_roles_confusion")
        if r["method"] == "adjacent"
    }
    rows = read("role_tree_confusion")
    assert len(rows) == 63
    data = {(v["subset"], v["method"], v["truth"]): v for v in rows}
    for (tag, m, k), v in data.items():
        old = prior[tag, k]
        assert int(v["seams"]) == sum(
            int(v[t]) for t in ("seam_equal", "ease", "gather")
        )
        assert int(v["amount"]) <= int(v["direction"]) <= int(v[k])
        assert all(
            v[t] == old[t] for t in ("seams", "present", "missing", "unsupported")
        )
        if m == "direct":
            assert all(v[t] == old[t] for t in v if t != "method")
        if m == "type":
            assert all(
                v[t] == data[tag, "tree", k][t]
                for t in ("seam_equal", "ease", "gather")
            )

    assert read("role_tree_gate") == [{"draw": "0", "mechanism": "0"}]
    assert data["novel", "tree", "ease"]["gather"] == "54"
    assert data["novel", "tree", "seam_equal"]["seam_equal"] == "1470"
