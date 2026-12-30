from itertools import permutations, product

from audit_ordered_instructions import annotated, match, rings
from compare_visible_repairs import pair

from experiments.structure.simultaneous_transfer import feasible


def fixture(ratios, truth=False, reverse=False, flag=0):
    sizes = {str(i): 2 for i in range(len(ratios))}
    seams = [((p, 0), (p, 1), flag) for p in sizes]
    if truth:
        gt = {
            pair(a, b): ("gather", b if reverse else a, r, 100.0)
            for (a, b, _), r in zip(seams, ratios, strict=True)
        }
        return rings(annotated((sizes, seams), truth=gt), True)
    return rings(
        annotated((sizes, seams), ops=[("gather", 0, r) for r in ratios]), True
    )


def measured(ratios):
    return {
        (str(i), j): 100 * (r if j == 0 else 1)
        for i, r in enumerate(ratios)
        for j in range(2)
    }


def test_individually_feasible_maps_cannot_be_combined():
    a = fixture([1.5, 2.0])
    b = fixture([2.0, 1.5], True)
    assert feasible(a, b)
    assert feasible(a, b, measured([1.5, 2.0]))
    assert not feasible(a, b, measured([2.0, 1.5]))
    assert not feasible(a, fixture([2.0, 1.5], True, flag=1))
    assert feasible(a, fixture([2.0, 1.5], True, reverse=True), measured([1.5, 2.0]))


def test_tolerance_and_donor():
    a = fixture([2.0])
    b = fixture([2.0], True)
    assert feasible(a, b, measured([2.06]))
    assert not feasible(a, b, measured([2.061]))
    assert not feasible(a, b, {("0", 0): 100, ("0", 1): 200})


def test_compare_with_all_three_component_permutations():
    ratios = [1.5, 1.54, 2.0]
    ref = fixture(ratios, True)
    for p in product(ratios, repeat=3):
        src = fixture(p)
        assert feasible(src, ref) == (match(src, ref) == 4)
        for actual in product(ratios, repeat=3):
            answer = any(
                all(
                    abs(v - r) * 100 / r <= 3 and abs(w / r - 1) * 100 <= 3
                    for v, w, r in zip(p, actual, perm, strict=True)
                )
                for perm in permutations(ratios)
            )
            assert feasible(src, ref, measured(actual)) == answer
