import pytest
from intervene_contact_amount import policy_ok, substitute_codes


def test_only_correctly_directed_nonmodal_gathers_change():
    stitches = [[["a", j], ["b", j], 0] for j in range(6)]
    pred = [["gather", 1, 1.4] for _ in stitches]
    a, b, c, d, e, _ = stitches
    ops = [
        ["gather", b[0], b[1], 1.5],
        ["gather", a[1], a[0], 2.0],
        ["gather", c[1], c[0], 1.1],
        ["ease", *d[:2], 0.04],
        ["seam_equal", *e[:2]],
    ]
    ratios, all_rules, ids = substitute_codes(stitches, pred, ops)
    assert ids == [1] and ratios == [["gather", 1, 2.0], *pred[1:]]
    assert all_rules == [
        ratios[0],
        ["gather", 0, 1.5],
        ["gather", 1, 1.1],
        0,
        0,
        pred[-1],
    ]
    assert policy_ok(pred, ratios) and not policy_ok(pred, all_rules)
    with pytest.raises(ValueError):
        substitute_codes(stitches, pred, ops + ops[:1])
    with pytest.raises(ValueError):
        substitute_codes(stitches[:4], pred[:4], ops)
