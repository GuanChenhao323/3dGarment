from experiments.structure.evaluate_atomic import ALL, coverage, decision


def test_same_atoms_can_form_unseen_bundle():
    key = ("p", "p")
    a, b = (0, 1, 0), (2, 3, 1)
    book = {"slots": [["p", 0, 4]], "bank": [[(*key, *v), []] for v in (a, b)]}
    domain = {("p",): [(), (1, 1, 1, 1)], key: [(), (a,), (b,)]}
    target = {("p",): (1, 1, 1, 1), key: (a, b)}
    c = coverage(target, book, domain)
    assert c["free"] == c["masks"] == 1 and c["bundles"] == 0
    target[key] = (a, (2, 3, 2))
    assert coverage(target, book, domain)["free"] == 0


def test_atomic_criteria():
    s = {
        (tag, m): {"incidence": 7, "oriented": 5, "full": 0}
        for tag in ("all", "novel")
        for m in ALL
    }
    assert not any(decision(s).values())
    s["novel", "free"].update(incidence=10, oriented=6, full=1)
    s["all", "free"]["full"] = 5
    assert all(decision(s).values())
    s["novel", "coupled"]["incidence"] = 8
    assert decision(s) == {"structural": 0, "instructions": 1}


def test_paired_program_metadata_never_enters_geometry_options():
    import pytest

    from experiments.structure.evaluate_atomic import geometry_options

    panel = {"name": "x", "verts": [0, 1, 2], "edges": [0, 1, 2]}
    seam = [["x", 0], ["x", 2], 1]
    geometry = {"meta": {}, "panels": [panel], "stitches": [seam]}
    annotated = {**geometry, "stitches": [[*seam, {"kind": "extra"}]]}
    assert geometry_options(annotated, geometry)[("x", "x")] == ((0, 2, 1),)
    with pytest.raises(ValueError):
        geometry_options({**annotated, "stitches": [[*seam[:2], 0, {}]]}, geometry)
