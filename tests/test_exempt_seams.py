import pytest
from exempt_seams import choices, close


def test_mask_retains_operands_and_does_not_execute_donor_amount():
    links = [["seam_equal", ["a", i], ["b", i]] for i in range(3)]
    pred = [
        ["seam_equal", ["b", 0], ["a", 0]],
        ["ease", ["a", 1], ["b", 1], 0.05],
        ["gather", ["b", 2], ["a", 2], 1.2],
    ]
    ctrl = {"equal": links, "emitted": pred, "procedure": links}
    opts, rev = choices(ctrl, lambda k: 100 if k[0] == "a" else (100, 109, 110)[k[1]])
    assert opts["mask"] == pred[:1] and opts["lookup_mask"] == links
    assert opts["add_ease"] == pred[:2] and opts["add_gather"] == pred[::2]
    assert opts["ratio"] == links[:2]
    assert rev == {"procedure": 0, "emitted": 1}
    with pytest.raises(ValueError):
        choices({**ctrl, "emitted": pred[::-1]}, lambda k: 1)


def test_threshold_is_symmetric():
    for a, b in ((0, 0), (11, 10), (20, 30)):
        assert not close(a, b) and not close(b, a)
    assert close(1, 1.099999)
    with pytest.raises(ValueError):
        close(float("nan"), 1)
