from audit_ordered_instructions import annotated

from experiments.structure.audit_position_support import attainable, distances, witness


def test_cyclic_free_counts():
    for mask in [(0, 1, 1, 0, 0), (1, 0, 1, 0), (0, 0, 0), (0, 0, 1)]:
        assert distances(witness(distances(mask), sum(mask))) == distances(mask)
    assert distances((1, 1, 0, 0)) == distances((0, 1, 1, 0))


def test_common_operation_and_structure_match():
    d = {"p": 3, "q": 4}
    old = annotated((d, [(("p", 0), ("q", 0), 0)]), ops=[0])
    target = annotated(
        ({"x": 5, "y": 4}, [(("x", 3), ("y", 1), 0)]), ops=[["ease", 0, 0.2]]
    )
    fixed = {"p": {(1, 0, 0)}, "q": {(1, 0, 0, 0)}}
    options = {
        "fixed": fixed,
        "pool": fixed,
        "training": {**fixed, "p": {(1, 0, 0, 0, 0)}},
    }
    match = {(m, q): cost for m, q, cost in attainable(old, options, target)}
    assert match["fixed", False] is None and match["pool", False] is None
    assert len(match["free", False]) == len(match["training", False]) == 1
    assert match["free", True] is None
