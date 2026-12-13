from audit_generated_connectivity import levels


def test_sewn_order_and_positions_are_distinct():
    sizes = {"x": 4, "y": 4}
    e = [(("x", 0), ("y", 1), 1), (("x", 1), ("y", 2), 0)]
    ref = sizes, e
    assert all(levels(ref, ref).values())
    moved = levels(({"x": 6, "y": 4}, e), ref)
    assert moved["runs"] and not moved["exact"]
    flip = levels((sizes, [(*e[0][:2], 0), e[1]]), ref)
    assert flip["partners"] and not flip["ordered"]
    shifted = levels((sizes, [e[0], (("x", 2), ("y", 2), 0)]), ref)
    assert shifted["ordered"] and not shifted["runs"]
    isolated = levels(({**sizes, "z": 5}, e), ref)
    assert isolated["ordered"] and not isolated["runs"]


def test_same_degrees_do_not_imply_partner_match():
    sizes = {"x": 4, "y": 4}
    ref = sizes, [((p, 0), (p, 1), 0) for p in sizes]
    pred = sizes, [(("x", i), ("y", i), 0) for i in range(2)]
    r = levels(pred, ref)
    assert r["degrees"] and not r["partners"]
    assert not any(levels(None, ref).values())
