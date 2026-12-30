import numpy as np
import pytest

from experiments.structure import reader_paths as p


def test_two_orders_and_failures():
    data = {k: np.zeros(3) for k in (*p.POLICIES, "geometry_raw", "program_raw")}
    data["program_raw"][0] = 1
    data["program_emitted"][0] = 1
    data["geometry_procedure"][1] = 1
    data["geometry_raw"][1] = 1
    effect = dict(p.effects(data, "t2"))
    np.testing.assert_equal(effect["total", "geometry_raw"], [1, -1, 0])
    np.testing.assert_equal(effect["average", "drawing"], [0.5, -1, 0])
    np.testing.assert_equal(effect["direct", "program_length"], [1, 0, 0])
    np.testing.assert_equal(effect["interaction", "drawing"], [1, 0, 0])
    assert ("first", "equal") not in dict(p.effects(data, "verified"))


def test_failure_is_retained():
    v = dict.fromkeys(
        [
            *p.FLAGS,
            "t2",
            "strict",
            "verified",
            "joint",
            "own",
            "full_rule",
            "complete",
            "t1_fail",
            "n_pred",
            "n_gt",
            "matched",
            "iou_ppm",
            "f1_ppm",
        ],
        0,
    )
    v["generation_rejected"] = 1
    raw = {**v, "status": "generation_rejected"}
    p.validate(v, raw)
    for key in ("ok", "f1_ppm", "matched", "t2", "joint"):
        with pytest.raises(ValueError):
            p.validate({**v, key: 1}, raw)


def test_repeated_draws_preserve_identical_designs():
    d = {
        k: dict.fromkeys([*p.METRICS, "iou_ppm", "f1_ppm"], 0)
        for k in (*p.POLICIES, "geometry_raw", "program_raw")
    }
    d[p.END]["t2"] = 1
    rows = p.summarize([d] * 8)
    assert len(rows) == 142
    (r,) = [
        r
        for r in rows
        if r["metric"] == "t2"
        and r["path"] == "direct"
        and r["step"] == "program_length"
    ]
    assert r["higher"] == 8 and r["ppm"] == r["lo_ppm"] == r["hi_ppm"] == 1000000
