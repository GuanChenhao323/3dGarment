from audit_ordered_bundles import levels
from audit_ordered_instructions import annotated, rings
from compare_visible_repairs import pair


def test_parallel_stitches_require_one_training_vector():
    a = (("p", 0), ("q", 0), 1)
    b = (("p", 1), ("q", 1), 0)
    shape = ({"p": 2, "q": 2}, [a, b])
    src = rings(annotated(shape, ops=[0, 0]), True)
    truth = {
        pair(*a[:2]): ("seam_equal", a[0], None, 50),
        pair(*b[:2]): ("gather", b[0], 1.5, 100),
    }
    tgt = rings(annotated(shape, truth=truth), True)
    eq = ("seam_equal", False, None, None)
    gather = ("gather", True, 1.5, None)
    options = {a[0]: [eq, gather], b[0]: [eq, gather]}
    assert levels(src, tgt, options) == (1, 1, 4)
    options[a[0]][1] = eq
    assert levels(src, tgt, options) == (1, 4, 4)
    options[b[0]][1] = ("gather", True, 1.1, None)
    assert levels(src, tgt, options) == (1, 3, 3)
