from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from attach_joint_ease import complete
from grade_neutral_joint import METHODS, evaluate, tables
from predict_receiver import solve
from project_neutral_joint import ARMS, READERS, policies

from tests.test_stitch_program import panels, record


def test_full_reader_can_remove_a_protected_gather():
    gather = ["gather", 1, 1.25]
    ease = ["ease", 0, 0.05]
    pred = {k: ([0, ease, gather], None) for k in READERS}
    frozen = complete([gather, 0, 0], [0, 0, 0], pred)
    result = policies(pred, frozen, [[100, 100], [100, 120], [100, 100]])
    assert result["interval"] == [0, ease, gather]
    assert frozen["interval"] == [gather, ease, 0]
    assert result["threshold"] == [0, ["gather", 1, 1.2], 0]
    assert result["separate"] == [gather, 0, 0]


def test_paired_shapes_and_reference_only_in_grade():
    ref = record()
    d = {"status": "ok", "geometry": panels()}
    rules = {k: [0, 0, 0] for k in ARMS}
    rules["interval"] = [0, ["ease", 0, 0.05], ["gather", 1, 1.25]]
    # Keep the HiGHS scheduler created by continuous projection separate from
    # the one-thread MILP planner, as in the actual command-line runs.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        solutions = worker.submit(solve, d, rules).result()
        p = {"rules": rules, "solutions": solutions}
        scores, proof = worker.submit(evaluate, d, p, ref, 1).result()
    assert "declared" not in p["solutions"]
    assert scores["raw"]["hits"] == 1
    assert scores["equal"]["full_rule"] == 0
    assert scores["interval"]["full_rule"] == scores["declared"]["full_rule"] == 1
    assert scores["raw"]["over"] == 1 and scores["raw"]["peak_um"] == 0
    assert scores["declared"]["hits"] == len(proof["privileged"]["ops"]) == 3
    for r in scores.values():
        assert r["peak_um"] <= 10000
        assert r["over"] == 1 - r["fixed"] + r["harmed"]
        assert r["joint"] == r["verified"] * r["full_rule"] * r["self_pass"]


def test_rejection_stays_in_every_arm():
    data, _ = evaluate({"status": "overflow"}, {"rejection": "overflow"}, None, None)
    result = tables([{"tags": ["all"], "scores": data}])
    assert {r["method"] for r in result["scores.csv"]} == set(METHODS)
    for r in result["scores.csv"]:
        assert r["n"] == r["generation_rejected"] == 1
        assert not r["verified"] and not r["joint"]


def test_development_gate_uses_unrounded_changes():
    from neutral_decisions import decide

    delta = {"joint": 0, "t1_fail": 0, "iou_ppm": -2000, "f1_ppm": -2000}
    assert decide("equal", 1, 1, [delta])["passes"]
    assert not decide("equal", 0, 1, [delta])["passes"]
    assert not decide("equal", 1, 0, [delta])["passes"]
    for k, v in (("joint", -1), ("t1_fail", 1), ("iou_ppm", -2001), ("f1_ppm", -2001)):
        assert not decide("equal", 1, 1, [delta, delta, delta | {k: v}])["passes"]
