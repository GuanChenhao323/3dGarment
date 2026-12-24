from experiments.structure.grade_ease_veto import decision, inventory


def test_fixed_trace_separates_nonmodal():
    g = ["gather", 1, 1.1]
    e = ["ease", 0, 0.08]
    a, b = ("a", 1), ("b", 2)
    trace = [
        {"source": "gt_match", "type": "gather", "gt": [a, b]},
        {"source": "unmatched"},
    ]
    labels, tab = inventory(
        {"base": [g, g], "interval": [e, 0]}, trace, {(a, b): ("gather", b, 1.3, 200.0)}
    )
    assert labels == {0: "nonmodal", 1: "unmatched"}
    assert tab["nonmodal"]["ease"] == tab["unmatched"]["seam_equal"] == 1


def test_gate_requires_whole_design_gain():
    x = {
        "signed_verified": 111,
        "signed_joint": 87,
        "t1_fail": 80,
        "nonmodal_hits": 10,
        "iou_ppm": 10**8,
        "f1_ppm": 10**8,
    }
    a = {k: x.copy() for k in ("keep", "weak", "random", "ease")}
    assert decision(a) == 0
    a["ease"].update(signed_verified=112, signed_joint=88)
    assert decision(a) == 1
    a["ease"]["nonmodal_hits"] -= 1
    assert decision(a) == 0
