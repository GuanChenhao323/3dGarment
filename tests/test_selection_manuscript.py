from pathlib import Path

from tests.test_boundary_beam_reports import read


def test_selection_and_shape_numbers():
    paper = Path("paper/manuscript.md").read_text(encoding="utf8")
    t = {
        r["selector"]: r
        for r in read("choose_drawing")
        if r["subset"] == "all" and r["execute"] == "mixed"
    }
    assert (
        t["mixed"]["verified"] == t["lookup"]["verified"] == "87"
        and t["equal"]["verified"] == "83"
    )
    assert [int(t[k]["joint"]) for k in ("mixed", "lookup", "equal")] == [69, 69, 70]
    assert "87 verified designs out of 500" in paper and "69, 69 and 70" in paper
    for k in ("geometry", "program"):
        z = next(
            r
            for r in read("pose_prior_changes")
            if (r["drawing"], r["subset"], r["method"], r["control"], r["metric"])
            == (k, "all", "pose", "raw", "complete")
        )
        assert (int(z["repair"]), int(z["harm"])) == (
            (34, 174) if k == "geometry" else (32, 147)
        )
    assert "34 and 32 violations while introducing 174 and 147" in paper
