from collections import Counter

from experiments.structure.grade_cover_count_marginals import errors


def test_error_locality_and_conflict():
    aa, ab, bc, ad = ("a", "a"), ("a", "b"), ("b", "c"), ("a", "d")
    result = errors(
        set("abc"),
        set("abd"),
        Counter({aa: 1, ab: 2, bc: 1}),
        Counter({aa: 1, ab: 1, ad: 1}),
        Counter({ab: 2, ad: 1}),
        {(ab, 2): 0, (ab, 1): 1, (ad, 0): 2, (ad, 1): 3},
        [0.6, 0.4, 0.1, 0.9],
    )
    retained = result["retained"]
    assert retained["fixed"] == retained["broken"] == retained["prefers_fixed"] == 1
    assert result["extra"]["prefers_old"] == 1
    assert result["missing"]["wrong"] == 1
    assert result["missing"]["under"] == 1
