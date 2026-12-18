import pytest
from gather_patch_ports import mark, search, variants


def boundary(n=5, i=1, flip=1):
    return (
        {"A": n, "B": 3, "C": 3},
        [(("A", 0), ("B", 0), 1), (("A", i), ("C", 0), flip)],
    )


def keys(g):
    return next(z for drop, kept, z in variants(g, 1, 2) if drop == ("C",))


def test_marked_location_and_direction():
    a = keys(boundary())
    b = keys(boundary(i=2))
    assert a["fixed"] == b["fixed"] and a["runs"] == b["runs"]
    assert (
        a["marked_fixed"] != b["marked_fixed"] and a["marked_runs"] != b["marked_runs"]
    )
    assert a == keys(boundary(flip=0))


def test_subdivision_and_nonempty():
    a = keys(boundary())
    b = keys(boundary(n=6))
    assert a["runs"] == b["runs"] and a["marked_runs"] == b["marked_runs"]
    assert a["fixed"] != b["fixed"] and a["marked_fixed"] != b["marked_fixed"]
    assert len(search(boundary(), boundary())) == 4
    assert not list(variants(boundary(), 2, 2))


def test_marking_preserves_one_stub_per_exposed_port():
    g = boundary()
    sizes, seams = mark(g, ("A",))
    assert len(sizes) == 4 and len(seams) == 2
    assert len(g[0]) == 3
    with pytest.raises(ValueError):
        mark(boundary(n=2), ("C",))
