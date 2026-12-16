from types import SimpleNamespace

import pytest
from draw_edit_readback import controls
from grade_edit_readback import ARMS, decision, tables


def pattern(values):
    return SimpleNamespace(
        edge=lambda k: SimpleNamespace(length=lambda: values[k[1]]),
        stitches=[SimpleNamespace(a=("p", i), b=("p", i + 1)) for i in (0, 2, 4)],
    )


def test_read_is_one_scalar_and_visible_is_independent_of_nontarget_program():
    x = [("p", i) for i in range(6)]
    ops = [
        ["seam_equal", x[0], x[1]],
        ["gather", x[3], x[2], 1.5],
        ["ease", x[5], x[4], 0.05],
    ]
    p = pattern([124, 100, 100, 121, 100, 100])
    jobs, floor = controls(p, ops, 1)
    assert not floor
    assert jobs["read"][1] == jobs["visible"][1] == ["gather", x[3], x[2], 1.05 * 1.21]
    assert jobs["default"][1][3] == 1.1 * 1.05
    assert jobs["read"][::2] == ops[::2] and ops[1][3] == 1.5
    assert jobs["visible"][0] == ["gather", x[0], x[1], 1.24]
    assert jobs["visible"][2] == ["seam_equal", x[4], x[5]]
    changed = [["gather", x[1], x[0], 2.2], ops[1], ["seam_equal", x[4], x[5]]]
    assert controls(p, changed, 1)[0]["visible"] == jobs["visible"]


def test_direction_and_addresses():
    ops = [["gather", ("p", i), ("p", i + 1), 1.2] for i in (0, 2, 4)]
    p = pattern([90, 100, 80, 81, 50, 60])
    jobs, floor = controls(p, ops, 0)
    assert floor == 1 and jobs["read"][0][3] == 1.05
    with pytest.raises(ValueError):
        controls(p, ops[:2], 0)


def test_denominators_and_decision():
    rows = []
    for i in range(388):
        r = {"rank": 113 + i, "status": "absent", "tags": ["all"]}
        if i < 276:
            r.update(
                status="unmatched",
                solver={k: {"failed": 0, "cut_fail": 0} for k in ARMS},
                floor=0,
            )
        if i < 134:
            r.update(
                status="stable",
                fresh=i < 46,
                complete=True,
                correct=True,
                methods={
                    k: {
                        "failed": 0,
                        "cut_fail": 0,
                        "hit": int(i < (51 if k == "stored" else 12)),
                        "harmed": 0,
                        "same": 1,
                        "full": 0,
                    }
                    for k in ARMS
                },
            )
        rows.append(r)
    result = tables(rows, False)
    assert decision(result)
    pair = [
        r
        for r in result["pairs.csv"]
        if r["method"] == "stored" and r["control"] == "read"
    ]
    assert [r["selected"] for r in pair][:2] == [388, 134]
    assert pair[0]["gain"] == pair[1]["gain"] == 39
    assert pair[0]["delta_ppm"] == round(39e6 / 388)
    assert pair[1]["delta_ppm"] == round(39e6 / 134)
    rows[0]["methods"]["read"]["full"] = 1
    assert not decision(tables(rows, False))
    with pytest.raises(ValueError):
        tables(rows[1:], False)
