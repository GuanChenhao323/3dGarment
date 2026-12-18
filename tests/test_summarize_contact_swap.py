from audit_swap_contacts import origin
from summarize_contact_swap import ORIGINS, gate, outcomes


def sample(arm):
    base = dict.fromkeys(
        (
            "generation_rejected",
            "solver_failed",
            "relation_rejected",
            "complete",
            "t1_fail",
            "t2",
            "over",
            "verified",
            "full_rule",
            "own",
            "joint",
            "iou_ppm",
            "f1_ppm",
        ),
        0,
    )
    scores = {m: {"emitted": {**base}} for m in ("free", "fixed", "host", "rotated")}
    graphs = {m: {"compatible": 0} for m in scores}
    scores[arm]["emitted"].update(
        complete=1, t2=1, verified=1, full_rule=1, own=1, joint=1
    )
    graphs[arm]["compatible"] = 1
    return {
        "scores": scores,
        "graphs": {"program": graphs},
        "owners": {k: k for k in scores},
        "missing": 1,
        "nonmodal": 1,
    }


def test_paired_decision_and_reversals():
    r = sample("free")
    assert gate([r])["advance"]
    assert not gate([r, sample("host")])["advance"]
    r["scores"]["fixed"]["emitted"]["joint"] = 1
    assert not gate([r])["advance"]
    r = sample("free")
    r["scores"]["host"]["emitted"]["iou_ppm"] = 5001
    assert not gate([r])["advance"]
    z = outcomes([r, sample("host")])
    assert z[0]["incompatible"] == z[1]["incompatible"] == 1


def test_count_both_ends_including_darts():
    edges = [("x", "y"), ("x", "z"), ("z", "z")]
    assert (
        tuple(origin(["seam_equal", [a, 0], [b, 1]], {"z"}) for a, b in edges)
        == ORIGINS
    )


def test_crossed_choice_uses_one_selector_and_one_policy():
    from summarize_contact_swap import EDITS, RULES, joint_choices

    rows = [sample("host"), sample("free")]
    for i, r in enumerate(rows):
        r["group"] = i
        r["select"] = {
            "choices": {
                m: {k: (m if i and k == "emitted" else "host") for k in RULES}
                for m in EDITS
            }
        }
        for values in r["scores"].values():
            values["emitted"]["n_pred"] = 6
            for k in RULES:
                values[k] = values["emitted"]
    res = joint_choices(rows)
    assert len(res["contact_choice.csv"]) == 14
    assert len(res["contact_choice_pairs.csv"]) == 48
    assert res["contact_choice.csv"][0]["verified"] == 2
