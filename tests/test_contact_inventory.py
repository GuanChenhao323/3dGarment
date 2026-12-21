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
