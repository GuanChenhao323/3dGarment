import numpy as np
from signed_amounts import donor_mask, one_donor


def test_one_occurrence_must_cover_two_requests():
    pairs = [(("a", i), ("b", i)) for i in range(2)]
    obj = {"stitches": [(a, b, 0) for a, b in pairs]}
    truth = {(a, b): ("gather", a, 1.5, 100.0) for a, b in pairs}
    links = [{"gt": p} for p in pairs]

    def hit(values):
        return one_donor([5, 5], np.log(values), [0, 1], [0, 1], obj, truth, links)

    assert not hit([[1.5, 2.0], [2.0, 1.5]])
    assert hit([[1.5, 2.0], [2.0, 1.5], [1.5, 1.5]])


def test_donor_mask_preserves_duplicates_and_side():
    x = donor_mask(6, np.log([1.4, 2.0, 1.4]), lambda v: v[1] == 1 and v[2] < 1.6)
    assert x.tolist() == [True, False, True]
