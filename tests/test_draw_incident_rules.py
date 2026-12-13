import pytest
from draw_incident_rules import ARMS, project, proposals
from predict_stitch_program import read


def test_limit(tmp_path):
    filename = tmp_path / "case.json"
    plans = proposals(None, None, None, None, "limit")
    task = (filename, {"rank": 1}, {"status": "limit"}, plans)
    assert project(task) == project(task)
    assert all(
        read(filename)["solutions"][k]["status"] == "generation_rejected" for k in ARMS
    )
    with pytest.raises(ValueError):
        project((filename, {"rank": 2}, *task[2:]))


def test_missing_op(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        project(
            (
                tmp_path / "case.json",
                {},
                {"status": "ok", "geometry": {"stitches": [1]}},
                {m: [] for m in ARMS},
            )
        )
