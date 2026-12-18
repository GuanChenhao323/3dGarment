import csv
from pathlib import Path

import numpy as np
import pytest
from generated_ease_tables import useful
from refine_generated_ease import impose, margin, original

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def test_original_canonical():
    v = {"variants": {"emitted": {"owner": "procedure"}, "procedure": {"id": 1}}}
    prior = {"owners": {"prior": "emitted"}, "solutions": {}}
    assert original(v, prior, "prior") == {"id": 1}
    prior["solutions"]["prior"] = {"id": 2}
    assert original(v, prior, "prior") == {"id": 2}


def test_total_motion():
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    ep = [(0, 1), (1, 2), (2, 0)]
    p = Pattern(
        "origin", {"a": Panel("a", pts, ep, [Line(pts[a], pts[b]) for a, b in ep])}, []
    )
    assert impose(p, {"a": pts + [6, 4]}).panels["a"].vertices[0, 1] == 4
    assert p.panels["a"].vertices[0, 1] == 0
    with pytest.raises(ValueError):
        impose(p, {"a": pts + [6, 5]})
    with pytest.raises(ValueError):
        impose(p, {"a": pts * np.nan})
    assert not margin(
        p, {"operations": [["seam_equal", ["a", 0], ["a", 1]]], "status": "ok"}
    )["before"]


def test_rule_requires_joint_and_retention():
    z = {
        "joint": 4,
        "verified": 4,
        "t2": 10,
        "t1_fail": 0,
        "iou_ppm": 100000,
        "f1_ppm": 100000,
        "n": 5,
    }
    assert not useful(z, z)
    assert useful({**z, "joint": 5, "verified": 5, "iou_ppm": 95000}, z)
    for k, v in [("verified", 3), ("t2", 9), ("f1_ppm", 94999), ("t1_fail", 1)]:
        assert not useful({**z, "joint": 5, k: v}, z)


def test_aggregated_changes():
    def read(name):
        with (
            Path(__file__).resolve().parents[1]
            / "reports"
            / ("generated_ease_" + name + ".csv")
        ).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    scores = {
        (r["stage"], r["method"]): r for r in read("scores") if r["support"] == "all"
    }
    for r in read("changes"):
        k = r["measure"]
        assert int(scores[r["stage"], r["method"]][k]) - int(
            scores[r["control_stage"], r["control"]][k]
        ) == int(r["difference"])
        if k in ("t2", "joint", "own", "verified", "bad_design", "t1_fail"):
            assert int(r["difference"]) == int(r["higher"]) - int(r["lower"])
    assert read("decision")[-1] == {"method": "reconsider_prior", "useful": "0"}
