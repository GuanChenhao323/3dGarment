import pytest
from draw_port_stream import ALL, owners, project


def test_alias():
    paths = {m: {"status": "ok", "actions": [1, 3]} for m in ALL}
    paths["dense"]["status"] = "limit"
    paths["ports"]["actions"] = [3, 1]
    assert owners(paths) == {
        "prefix": "prefix",
        "dense": "dense",
        "refilled": "prefix",
        "ports": "ports",
    }


def test_project():
    assert all(
        v["status"] == "generation_rejected"
        for v in project({"paired": {"status": "limit"}}).values()
    )
    z = {
        "paired": {"status": "ok", "geometry": {"stitches": [1]}},
        "prefix": {"geometry": {"stitches": [2]}},
        "rules": {},
    }
    with pytest.raises(ValueError, match="Different stitch"):
        project(z)
    z["prefix"] = z["paired"]
    with pytest.raises(ValueError, match="Missing rule"):
        project(z, lambda g, r: {})
