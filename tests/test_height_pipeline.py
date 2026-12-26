"""End-to-end check with an independent gathering declaration."""

from math import dist

from experiments.structure import grade_height_programs as m
from sewable.gen.stitch_program import compact
from tests.test_stitch_program import panels, record


def gather_case(side=1):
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
    return ans["height"], draft, ref


def score_gather(side=1):
    scores, draft, _ = gather_case(side)
    return (
        scores,
        draft["solutions"]["height_predicted"]["step"],
        draft["drawing"]["geometry"]["panels"],
    )


def test_equal_projection_can_destroy_valid_gather():
    scores, _, _ = score_gather()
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
    scores, step, original = score_gather(side=0)
    wrong = scores["predicted"]
    lengths = []
    for panel in original:
        first, second = panel["verts"][:2]
        delta = step["solution"]["panels"][panel["name"]]["shift"]
        moved = [
            [x + step["factor"] * dx for x, dx in zip(point, shift, strict=True)]
            for point, shift in zip((first, second), delta[:2], strict=True)
        ]
        lengths.append(dist(*moved))
    receiver, donor = lengths
    assert round(receiver, 2) == 100 and round(donor, 2) == 90.91
    assert round(abs(donor / 1.1 - receiver), 2) == 17.36
    assert 0 < wrong["peak_um"] <= 10000
    assert wrong["self_pass"] == wrong["complete"] == 1
    assert wrong["t2"] == wrong["strict"] == wrong["harmed"] == 1
    assert wrong["f1_ppm"] == 1000000 and wrong["directed"] == 0
    assert wrong["full_rule"] == wrong["verified"] == wrong["joint"] == 0
