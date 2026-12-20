import pytest
from audit_ordered_instructions import annotated
from boundary_bundles import compile_actions

from experiments.structure.sewn_addresses import (
    assignments,
    audit,
    decisions,
    drift,
    fit,
    ordinal,
    restore,
    scores,
    structure,
    summarize_details,
)


def g(names="ab", extra=0, flip=1):
    a, b = names
    return {
        "panels": [
            {"name": a, "edges": [0] * (3 + extra)},
            {"name": b, "edges": [0] * 2},
        ],
        "stitches": [[[a, extra], [b, 0], flip], [[a, extra + 1], [a, extra + 2], 0]],
        "relations": [["gather", 1, 1.3], 0],
    }


def labelled(v):
    return annotated(structure(v), ops=[0] * len(v["stitches"]))


def test_two_sides_and_insertion():
    a, b = g(), g(extra=2)
    b["stitches"][0][:2] = b["stitches"][0][1::-1]
    b["relations"][0][1] = 0
    idx = assignments(b, labelled(a))
    assert idx["a", 2] == {("a", 0)}
    assert idx["b", 0] == {("b", 0)}
    assert ordinal(a)[1]["a", 0] == ordinal(b)[1]["a", 2]
    bank, _ = fit([a])
    assert decisions(b, bank)["votes"]["ordinal"]["ops"] == b["relations"]
    z = audit(decisions(b, bank), decisions(a, bank), labelled(a))
    assert all(v["drift"] == "edge" and v["kept"] for v in z)
    with pytest.raises(ValueError, match="signed order"):
        assignments(g(flip=0), labelled(a))


def test_repeated_components_and_global_check():
    a, b = g(), g("cd")
    h = {k: a[k] + b[k] for k in a}
    opts = assignments(h, labelled(h))
    assert opts["a", 0] == {("a", 0), ("c", 0)}
    assert opts["b", 0] == {("b", 0), ("d", 0)}
    d = decisions(h, fit([h])[0])
    assert all(x["drift"] == "ambiguous" for x in audit(d, d, labelled(h)))
    with pytest.raises(ValueError, match="signed order"):
        assignments(h, labelled(b))


def test_swap_symmetry_and_isolate():
    obj = {
        "panels": [{"name": p, "edges": [None] * 2} for p in "abc"],
        "stitches": [[["a", 0], ["b", 0], 1]],
        "relations": [0],
    }
    assert assignments(obj, labelled(obj))["a", 0] == {("a", 0), ("b", 0)}
    compressed = ordinal(obj)[0]
    assert len(compressed["panels"][2]["edges"]) == 1
    assert scores(decisions(obj, fit([obj])[0]), labelled(obj)) == {
        "named": 4,
        "ordinal": 4,
    }


def test_restore_stored_reversal_and_guard():
    keys = [("a",), ("b",), ("a", "b")]
    options = [(0, 1, 0), (1, 0, 0), ((1, 0, 3),)]
    vocab = [[(), q] for q in options]
    acts = compile_actions(dict(zip(keys, options, strict=True)))
    case = {"actions": acts, "picks": [1, 1, 1]}
    assert restore(keys, vocab, case)["stitches"] == [[["b", 0], ["a", 1], 1]]
    with pytest.raises(ValueError, match="replay"):
        restore(keys, vocab, {**case, "actions": []})


def test_address_and_change_groups():
    a, b = ("a", 1), ("b", 2)
    assert drift(a, b, a, b, {"a": 2, "b": 3}, {"a": 3, "b": 3}) == "size"
    assert drift(a, b, a, ("c", 0), {}, {}) == "panel"
    d = summarize_details(
        [
            {"drift": "edge", "named": p, "kept": 1}
            for p in ([4, 2], [1, 3], [2, 2], [3, 4])
        ],
        "named",
    )
    assert [
        d[k]
        for k in (
            "unique",
            "broken",
            "repaired",
            "retained_error",
            "retained_correct",
            "full_loss",
            "full_gain",
        )
    ] == [4, 1, 1, 1, 1, 1, 1]
