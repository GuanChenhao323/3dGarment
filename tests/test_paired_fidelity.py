import pytest
from paired_fidelity import EXP, GRID, M, differences, qualify, surface


def test_grid_agrees_with_literal_common_floors_including_ties():
    a = [(M, 0), (0, M), (M // 2, M), (M // 2, M), (0, 0)]
    b = [(M, M // 2), (M, M // 2)]
    stats, z = surface(a, b)
    assert stats["positive"] == stats["negative"] == EXP // 4
    assert stats["tied"] == EXP // 2 and stats["net"] == 3 and not stats["integral"]
    for i, x in enumerate(GRID):
        for j, y in enumerate(GRID):

            def literal(values, x=x, y=y):
                return sum(u >= x and v >= y for u, v in values)

            assert z[i, j] == literal(a) - literal(b)
    assert surface([], [])[0]["tied"] == EXP
    with pytest.raises(ValueError):
        surface([(M + 1, 0)], [])


def point(i, f, t, reject=0):
    return {
        "iou_ppm": i,
        "f1_ppm": f,
        "t2": t,
        "verified": t,
        "generation_rejected": reject,
        "lost": 0,
        "reassigned": 0,
    }


def test_directional_accounting_and_rejection():
    a = point(60, 40, 1)
    b = point(62, 39, 0)
    c = point(0, 0, 0, 1)
    g = differences([(a, b), (a, c)], "t2", "gain")
    assert g["neither_down"] == g["iou_down"] == g["rejected_loser"] == 1
    assert g["preserved_verified_accepted"] == 0
    l = differences([(b, a)], "t2", "loss")
    assert l["iou_down"] == 1 and l["f1_delta"] == -1
    with pytest.raises(ValueError):
        differences([(b, a)], "t2", "gain")


def test_paired_integral_includes_pass_to_pass_changes():
    a = point(M, M, 1)
    b = point(M // 2, M, 1)
    c = point(0, 0, 0)
    s, _ = qualify([(a, b), (b, c), (c, a)], "t2")
    assert s["net"] == s["integral"] == 0
    assert s["lo_ppm"] < 0 < s["hi_ppm"]
