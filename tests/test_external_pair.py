"""Exercise failure denominators and correspondence checks before external decoding."""

import decode_external_8b as ext
import grade_external_8b as grade
import pytest
from project_stitch_addresses import draw
from score_stitch_program import parse_output

from sewable.gen.stitch_program import targets
from tests.test_stitch_program import record


def test_path_disclosure():
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return str(messages)

    row = {"rank": 1, "images": ["style.png"], "design_id": 1, "garment_id": 1}
    with pytest.raises(ValueError, match="Image path"):
        ext.audit_prompt(Processor(), [row])


def test_all_rejected():
    source = {a: grade.drawings("", a, draw("", a, None)) for a in grade.ARMS}
    target = parse_output(targets(record())["geometry"], "geometry")[0]
    scores = grade.compare(source, source, target)
    assert len(scores) == 12
    assert all(
        r["generation_rejected"] and not r["scored"] and r["gt_links"] > 0
        for r in scores.values()
    )
    rows = [
        {"family": f, "results": scores}
        for f in grade.FAMILIES
        for _ in range(grade.SAMPLE)
    ]
    with pytest.raises(ValueError):
        grade.tables(rows[:-1])
    results = grade.tables(rows)
    assert all(
        r["generation_rejected"] == r["n"] and r["cd_um"] == ""
        for r in results["scores.csv"]
    )
    for r in results["pairs.csv"]:
        assert r["tied"] == r["n"]
        assert (r["lo_ppm"] == "") == r["control"].startswith("shift_")


def test_identity_and_rejection():
    text = targets(record())["geometry"]
    p = parse_output(text, "geometry")[0]
    s = grade.score(("scored", p, 0), p)
    assert s["exact"] == s["complete"] == 1 and s["high_ppm"] == s["f1_ppm"] == 1000000
    v = {"status": "solver_failed"}
    variants = {k: v for k in grade.POLICIES}
    variants["emitted"] = {"status": "relation_rejected"}
    out = grade.drawings(text, "program", {"variants": variants})
    assert out["raw"][0] == "scored" and out["emitted"][0] == "relation_rejected"
    assert grade.score(out["equal"], p)["solver_failed"] == 1
    variants["emitted"] = {"status": "ok", "operations": []}
    with pytest.raises(ValueError, match="Changed requests"):
        grade.drawings(text, "program", {"variants": variants})
