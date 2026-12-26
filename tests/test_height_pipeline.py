"""End-to-end check with an independent gathering declaration."""

from experiments.structure import grade_height_programs as m
from sewable.gen.stitch_program import compact
from tests.test_stitch_program import panels, record


def score_gather(side=1):
    obj = panels()
    obj["meta"]["n_stitches"] = 1
    obj["stitches"] = obj["stitches"][:1]
    for p, w, h in zip(obj["panels"], [100, 110], [65, 250]):
        p["place"] = [0] * 6
        p["verts"] = [[0, 0], [w, 0], [w, h], [0, h]]
    d = {"status": "ok", "geometry": obj}
    height = {
        "stitches": obj["stitches"],
        "operations": [["gather", side, 1.1]],
        "mode": [0],
    }
    rules = {"equal": [0], "height_mode": [0], "height_predicted": height["operations"]}
    draft = {
        "drawing": d,
        "baseline": 0,
        **m.pred.exe.legacy.transfer(d, {"rules": {}, "solutions": {}}, rules),
    }
    ref = record()
    ref["geometry_text"] = compact(
        {**obj, "stitches": [[*obj["stitches"][0], 100, 110]]}
    )
    ref["messages"][-1]["content"][0]["text"] = compact(
        {"constraints": [["gather", ["b", 0], ["a", 0], 1.1]]}
    )
    ans, _ = m.entry_scores(
        draft,
        ["height"],
        {"height": height},
        {"height": {"oriented": 1, "exact": 1, "incidence": 1}},
        ref,
        m.audit.structure(obj),
        m.audit.reference(ref),
        {},
    )
    return ans["height"]


def test_equal_projection_can_destroy_valid_gather():
    scores = score_gather()
    assert scores["raw"]["peak_um"] == 0
    assert scores["raw"]["verified"] == 1
    assert scores["mode"] == scores["equal"]
    wrong = scores["equal"]
    assert 0 < wrong["peak_um"] <= 10000
    assert wrong["self_pass"] == 1
    assert wrong["full_rule"] == wrong["verified"] == wrong["joint"] == 0
    good = scores["predicted"]
    assert good["peak_um"] == 0
    assert (
        good["self_pass"] == good["full_rule"] == good["verified"] == good["joint"] == 1
    )


def test_reversing_gather_cannot_pass_by_self_consistency():
    wrong = score_gather(side=0)["predicted"]
    assert 0 < wrong["peak_um"] <= 10000
    assert wrong["self_pass"] == wrong["complete"] == 1
    assert wrong["full_rule"] == wrong["verified"] == wrong["joint"] == 0
