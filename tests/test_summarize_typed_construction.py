from check_plan_evidence import render
from summarize_typed_construction import compare_maps, gates


def test_exact_margin_and_controls():
    scores = [
        {
            "method": k,
            "support": "all",
            "n": 500,
            "joint": 20 if k == "early" else 19,
            "verified": 30,
            "t1_fail": 3,
            "iou_sum": 300000000 if k == "early" else 301000000,
            "f1_sum": 300000000,
        }
        for k in ("early", "equal_start", "separate_start", "no_ease", "mode")
    ]
    pairs = [
        {"method": "early", "control": k, "metric": "joint", "lo_ppm": 2, "graph_lo": 1}
        for k in ("mode", "no_ease")
    ]
    a, b = gates(scores, pairs)
    assert a["pass_all"] and b["pass_all"]
    assert render([a, b])
    scores[1]["joint"] = 21
    assert [v["pass_all"] for v in gates(scores, pairs)] == [0, 1]
    scores[0]["iou_sum"] -= 1
    assert not any(v["pass_all"] for v in gates(scores, pairs))


def test_overlapping_reasons_and_address_changes():
    y = {"joint": 1, "verified": 1, "full_rule": 1, "self_pass": 1, "complete": 1}
    x = {**y, "joint": 0, "verified": 0, "full_rule": 0}
    proof = {"initial": {"correspondence": [{"gt": [0, 1]}]}}
    row = {"scores": {"a": x, "b": y}, "proof": {"a": proof, "b": proof}}
    z = compare_maps([row], "a", "b")
    assert (
        z["loss_same"]
        == z["loss"]
        == z["loss_fail_verified"]
        == z["loss_fail_full_rule"]
        == 1
    )
    assert z["loss_fail_self_pass"] == 0
