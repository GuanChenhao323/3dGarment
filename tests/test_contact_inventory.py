from audit_ordered_instructions import annotated, rings

from experiments.structure import contact_inventory as m


def pieces(names, targets):
    links = []
    sizes = {}
    ops = []
    for i, kind in enumerate(targets):
        p = names[0]
        q = names[i + 1]
        a = (p, sizes.get(p, 0))
        b = (q, sizes.get(q, 0))
        sizes[p] = a[1] + 1
        sizes[q] = b[1] + 1
        links.append((a, b, 0))
        ops.append(0 if not kind else ["ease", 0, 1.05])
    sizes, labels = annotated((sizes, links), ops=ops)
    return rings(
        (sizes, {u: (v, f, (*z[:3], 100.0)) for u, (v, f, z) in labels.items()}), True
    )


def test_contact_assignment():
    a = pieces("abbb", [1, 0, 0])
    b = pieces("xYYY", [0, 1, 0])
    v = m.cost(a, b, {})
    assert v["global"] == v["contact"] == 0 and v["mode_contact"] == 1
    assert v["pairs"] == v["fallback"] == 1


def test_inventory_shortfall():
    a = pieces("abbc", [1, 0, 0])
    b = pieces("xyyz", [0, 0, 1])
    v = m.cost(a, b, {(("a", "b"), 2): (2, 0, 0), (("a", "c"), 1): (0, 1, 0)})
    assert not v["global"] and v["contact"] == v["address"] == 2
    assert not v["mode_contact"] and not v["fallback"]
    assert m.deficit((2, 0, 1), (1, 2, 0)) == 2


def test_inventory_reports():
    from tests.test_plan_evidence_tables import read

    b, c = read("contact_inventory")
    assert b["method"] == "star" and c["method"] == "keep"
    order = next(r for r in read("substitute_order") if r["method"] == "star")
    extra = next(r for r in read("substitute_audit_novel") if r["method"] == "joint")
    assert (b["ordered"], b["address"]) == (order["oriented"], order["kind"])
    assert (c["ordered"], c["address"]) == (extra["keep_oriented"], extra["keep_kind"])
    for r in (b, c):
        assert (
            r["n"] == 42 and r["ordered"] >= r["global"] >= r["contact"] >= r["address"]
        )
        assert r["global_errors"] <= r["contact_errors"] <= r["address_errors"]
        assert r["mode_global_errors"] <= r["mode_contact_errors"]
        assert r["mode_contact"] == r["contact"] + r["mode_gain"] - r["mode_loss"]
    gate = read("contact_inventory_gate")[0]
    assert gate["count_error"] == int(2 * c["global"] < c["ordered"])
    assert gate["test_mode"] == int(c["mode_contact"] >= 2 + c["contact"])


def test_optimal_confusions():
    from experiments.structure.type_confusion_bounds import limits

    a = (1, 0, 0, 0, 0, 0)
    b = (0, 1, 0, 0, 0, 0)
    c = (0, 0, 1, 1, 0, 0)
    empty = (0,) * 6
    values = {(0, 0): [a, b], (1, 1): [empty], (0, 1): [c], (1, 0): [empty]}
    low = limits(values, 2, 3, 1)
    assert low[:4] == [[0, 1], [0, 1], [0, 0], [0, 0]]
    assert low[6] == [1, 1]
    values[(0, 1)] = [empty]
    values[(1, 0)] = [(0, 0, 0, 1, 0, 0)]
    assert limits(values, 2, 3, 1)[3] == [0, 1]
