from audit_ordered_instructions import annotated, rings

from experiments.structure import grade_port_panels as g
from sewable.gen.stitch_program import compact


def test_gate_with_failure_counted():
    f = g.rejection()
    assert f["rejected"] and not f["available"] and not f["program_joint"]
    assert all(f[m + "_generation_rejected"] for m in g.DRAWS)
    a = {
        "support": "all",
        "n": 500,
        "program_joint": 80,
        "program_iou_ppm": 300000000,
        "program_f1_ppm": 301000000,
        "method": "plain",
    }
    b = {**a, "method": "typed", "program_joint": 85, "program_f1_ppm": 300000000}
    assert g.decision([a, b])["beats_plain"] == 1
    b["program_f1_ppm"] -= 1
    assert not g.decision([a, b])["beats_plain"]


def test_discrete_and_complete_projection():
    types = ["line"] * 4
    st = [[["a", 0], ["b", 0], 0]]
    plan = {"slots": {"a": types, "b": types}, "stitches": st, "operations": [0]}
    panels = {
        k: {
            "name": k,
            "verts": [[0, 0], [100, 0], [100, h], [0, h]],
            "edges": [["line"] for _ in types],
            "place": [0, 0, 0, 0, 0, 0],
        }
        for k, h in zip(("a", "b"), (80, 60), strict=True)
    }
    obj = g.model.geometry(plan, panels)
    ref = {
        "geometry_text": compact(obj),
        "messages": [
            {
                "content": [
                    {"text": compact({"constraints": [["seam_equal", *st[0][:2]]]})}
                ]
            }
        ],
    }
    truth = g.old.reference(ref)
    expected = g.old.expected(*truth)
    ann = annotated(g.layout.layout(plan), truth=expected)
    target = (
        ann,
        g.layout.graphs.network(g.layout.graphs.s.bundles(ann)),
        rings(ann, True),
        rings(ann, False),
    )
    assert g.layout.score(plan, target)["common"]
    assert g.layout.score({"failure": 1}, target)["rejected"]
    entry = g.model.project.solve(
        {"status": "ok", "geometry": obj}, {"equal": [0], "program": [0]}
    )
    z, _ = g.grade(obj, [0], entry["solutions"], ref, truth, expected)
    assert z["complete"] and z["program_verified"] and z["feasible"] and z["raw_joint"]
    assert z["program_joint"] == z["equal_joint"] == 1
    assert set(z) == set(g.rejection())
