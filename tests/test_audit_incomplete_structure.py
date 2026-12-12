import pytest
from audit_incomplete_structure import choose, classify, options, transfer


def panel(sizes, links):
    return {
        "meta": {},
        "panels": [
            {"name": k, "verts": [0] * v, "edges": [0] * v} for k, v in sizes.items()
        ],
        "stitches": links,
    }


def test_multiplicity_and_self_seams():
    sizes = {"a": 4, "b": 4}
    paired = (sizes, [(("a", 0), ("b", 1), 1), (("a", 1), ("b", 2), 1)])
    inside = (sizes, [(("a", 0), ("a", 1), 1), (("b", 0), ("b", 1), 1)])
    assert classify(paired, inside) == "incompatible"
    assert classify((sizes, paired[1][:1]), paired) == "missing_connected"
    assert classify((sizes, inside[1][:1]), paired) == "missing_wiring"
    assert classify(({"a": 4}, inside[1][:1]), paired) == "missing_panels"
    flipped = (sizes, [(a, b, 0) for a, b, _ in paired[1]])
    assert classify(paired, flipped) == "multi"


def test_crossing_free_runs_and_gather_direction():
    a, b = ("a", 3), ("b", 1)
    x, y = ("x", 0), ("y", 2)
    src = ({"a": 5, "b": 4}, [(a, b, 1)])
    dst = ({"x": 3, "y": 4}, [(x, y, 1)])
    assert classify(src, dst) == "free"
    n, v = options(panel(*src), panel(*dst), "free")
    mapping = choose(n, v, lambda m: int(m[a] != x))
    assert transfer(mapping, [["gather", b, a, 1.2]]) == [["gather", y, x, 1.2]]
    with pytest.raises(ValueError):
        transfer({b: y}, [["gather", b, a, 1.2]])


def test_permutation_of_two_components():
    a = (("a", 0), ("a", 1), 1)
    b = (("b", 1), ("b", 2), 1)
    v = ({"a": 4, "b": 4}, [a, b])
    assert classify(v, v) == "exact"
    n, opts = options(panel(*v), panel(*v), "exact")
    picked = choose(n, opts, lambda m: sum(x[0] == y[0] for x, y in m.items()))
    assert len(picked) == 4 and all(x[0] != y[0] for x, y in picked.items())
