"""Check the canonical traversal against the older directed incidence graph test."""

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_generated_topology import shape_equivalent
from stitch_topology import Inventory, contour_key, decoded, structure


def pattern(sizes, pairs):
    return SimpleNamespace(
        panels={
            n: SimpleNamespace(endpoints=[(i, (i + 1) % k) for i in range(k)])
            for n, k in sizes.items()
        },
        stitches=[SimpleNamespace(a=a, b=b, flip=flag) for a, b, flag in pairs],
    )


def test_root_name_order_and_component_invariance():
    a = {"a": 4, "b": 6, "iso": 3}
    x = [(("a", 0), ("b", 0), 1), (("b", 2), ("b", 4), 0), (("a", 3), ("b", 3), 1)]
    b = {"z": 3, "left": 6, "right": 4}
    y = [
        (("left", 2), ("right", 1), 1),
        (("left", 3), ("left", 1), 0),
        (("left", 5), ("right", 2), 1),
    ]
    assert contour_key(a, x) == contour_key(b, y)
    assert contour_key(a, x, True) == contour_key(b, y, True)
    y[1] = (*y[1][:2], 1)
    assert contour_key(a, x) != contour_key(b, y)
    assert contour_key(a, x) != contour_key({"a": 4, "b": 6}, x)


def test_subdivision_adjacency_repeated_edge_and_orientation():
    index = Inventory()
    x = [(("a", 0), ("b", 1), 1), (("a", 1), ("b", 3), 0)]
    index.add(({"a": 3, "b": 4}, x))

    def seen(s, pairs=x):
        return index.seen(index.keys((s, pairs)))

    assert seen({"a": 3, "b": 4}) == (1, 1, 1)
    assert seen({"a": 5, "b": 4}) == (1, 1, 0)
    assert seen({"a": 5, "b": 4}, x[:1]) == (1, 0, 0)
    assert seen({"a": 5, "b": 4, "c": 4}) == (0, 0, 0)
    with pytest.raises(ValueError):
        seen({"a": 5, "b": 4}, x + x)
    assert index.keys(({"a": 5, "b": 4}, x + x), prediction=True)[1:] == (None, None)
    with pytest.raises(ValueError):
        structure(
            {"meta": {}, "panels": [{"name": "x", "verts": [], "edges": [], "ep": []}]}
        )
    with pytest.raises(ValueError):
        contour_key({"a": 3}, x)


def test_cycle_order_and_gaps_match_independent_isomorphism():
    sizes = {"a": 4, "b": 4}
    base = None
    for perm in itertools.permutations(range(4)):
        for flags in ((1, 1, 1, 1), (1, 0, 1, 0)):
            pairs = [(("a", i), ("b", j), flags[i]) for i, j in enumerate(perm)]
            current = pattern(sizes, pairs)
            key = contour_key(*decoded(current))
            if base is None:
                base = (current, key)
            assert (key == base[1]) == shape_equivalent(base[0], current, True)
    bad = pattern(sizes, pairs)
    bad.panels["a"].endpoints = [(0, 1), (1, 0), (2, 3), (3, 2)]
    with pytest.raises(ValueError):
        decoded(bad)


def test_support_uses_reference_and_keeps_rejected_methods():
    from score_stitch_program import METHODS, assess, reference
    from score_stitch_support import compare, rollup

    from sewable.gen.stitch_program import targets
    from tests.test_stitch_program import record

    r = record()
    gt = reference(r)
    output = targets(r)
    lut = Inventory()
    rows = []
    for i in (1, 2):
        if i == 2:
            lut.add(decoded(gt[0]))
        for a in METHODS:
            text = output[a] if i == 1 else ""
            group, trace = assess(i, a, text, *gt)
            table = {(i, a, s["method"]): s for s in group}
            rows += compare(lut, r, {"rank": i}, a, trace, table)
    summary = rollup(rows, 2)
    assert summary["all"]["program_predicted"]["n"] == 2
    assert summary["new_panels"]["program_predicted"]["exact"] == 1
    assert summary["seen"]["geometry_raw"]["exact"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        rollup(rows[:-1], 2)
    rows[0]["group"] = "seen"
    with pytest.raises(ValueError, match="Different target"):
        rollup(rows, 2)


def test_equal_size_standardization():
    from summarize_stitch_novelty import overlap

    data = [
        {"size": n, "seen": flag, "same_exact": hit, "joint": hit, "t2": hit}
        for n, flag, hit in (
            (1, 0, 1),
            (1, 0, 0),
            (1, 1, 0),
            (2, 0, 1),
            (2, 1, 1),
            (2, 1, 1),
            (3, 0, 1),
        )
    ]
    r = overlap(data, ["size"])
    assert r["n_unseen"] == 3 and r["n_seen"] == 3
    assert r["joint"]["seen_standardized"] == pytest.approx(1 / 3)
    assert r["joint"]["unseen"] == pytest.approx(2 / 3)
