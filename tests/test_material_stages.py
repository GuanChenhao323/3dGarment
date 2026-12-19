import numpy as np
import pytest
import torch
from material_stages import ARMS, RAYS, change, check, lattice, ray_goal, tables
from train_material_choice import rules


def test_ray_lengths_and_order():
    sizes = [(100.0, 50.0), (1, 2), (53.0, 413.0)]
    rays = rules(torch.arange(len(RAYS)))
    assert np.allclose(lattice(sizes), [[ray_goal(s, a) for a in rays] for s in sizes])
    assert np.allclose(ray_goal((100, 50), 0), (75, 75))
    op = ["gather", None, None, 2.0]
    assert check([100, 50], op, 0)
    assert not check([100, 50], op, 1)
    assert check([50, 100], op, 1)
    assert check([103, 100], ["seam_equal"], 1)
    assert not check([103.01, 100], ["seam_equal"], 0)
    assert check([110, 100], ["ease", None, None, 0.1], 0)
    assert not check([110, 100], ["ease", None, None, 0.1], 1)
    with pytest.raises(ValueError):
        lattice([(-1, 4)])


def test_contrasts_preserve_denominators():
    assert change(0, 0) == "same"
    assert change(0, ["gather", 0, 1.2]) == "presence"
    assert change(["gather", 0, 1.2], ["gather", 1, 1.2]) == "direction"
    assert change(["gather", 0, 1.2], ["gather", 0, 1.3]) == "amount"
    item = {
        "requested": 2,
        "targets": 2,
        "complete": 1,
        "labels": [
            {"kind": "gather", "difference": "amount", "possible": 1},
            {"kind": "ease", "difference": "same", "possible": 1},
        ],
        "arms": {
            k: {
                "ideal": [0, 1],
                "closed": [0],
                "final": [0, 1] if k == "declared" else [1],
            }
            for k in ARMS
        },
    }
    empty = {
        "requested": 1,
        "targets": 2,
        "complete": 0,
        "labels": [],
        "arms": {k: {"ideal": [], "closed": [], "final": []} for k in ARMS},
    }
    out = tables([item, empty])
    r = next(
        x
        for x in out["mstage_pairs.csv"]
        if x["support"] == "changed" and x["stage"] == "final"
    )
    assert r["gain"] == r["matched"] == 1 and r["loss"] == 0
    r = next(
        x
        for x in out["mstage_designs.csv"]
        if x["method"] == "declared" and x["stage"] == "final"
    )
    assert r["full"] == 1 and r["n"] == 2 and r["matched"] == 2
