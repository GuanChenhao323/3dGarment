"""Sharing requires exact action identity on a given image."""

import pytest
from draw_mask_degrees import assign
from grade_simultaneous import FIELDS
from verify_conditional_links import SELF
from verify_mask_degrees import tables


def plan(*actions):
    return {"actions": list(actions)}


def test_cache_checks_actions_not_just_degrees():
    previous = {"joint": plan(1, 2), "conditional": plan(2, 1), "half": plan(1, 2)}
    new = {"joint": plan(1, 2), "weight": plan(2, 1), "degree": plan(3, 1)}
    assert assign(new, previous) == {
        "joint": "joint",
        "weight": "conditional",
        "degree": "degree",
    }
    new["weight"] = plan(3, 1)
    assert assign(new, previous) == {
        "joint": "joint",
        "weight": "weight",
        "degree": "weight",
    }
    new["joint"] = plan(2, 1)
    with pytest.raises(ValueError):
        assign(new, previous)


def test_design_bootstrap_scales():
    rows = []
    for i in range(4):
        scores = {
            k: dict.fromkeys(FIELDS + SELF, 0) for k in ("joint", "weight", "degree")
        }
        scores["degree"].update(verified=int(i == 0), iou_ppm=40000, matched=3)
        scores["weight"].update(iou_ppm=30000, matched=1)
        rows.append({"tags": ["all"], "scores": scores})
    t = tables(rows)
    pairs = {
        v["metric"]: v
        for v in t["pairs.csv"]
        if v["method"] == "degree" and v["control"] == "weight"
    }
    assert pairs["verified"]["higher"] == 1
    assert pairs["verified"]["same"] == 3
    assert pairs["verified"]["delta_ppm"] == 250000
    assert pairs["iou_ppm"]["delta_ppm"] == 10000
    assert pairs["matched"]["delta_ppm"] == 2000000
