import pytest
from draw_assignment_prior import ARMS, programs
from report_assignment_prior import CONTRASTS, ORDER, advance


def test_differences():
    score = {"free": 8, "adaptive": 11, "role": 10, "combined": 18}
    values = {
        k: sum(v * score[m] for v, m in zip(weights, ORDER, strict=True))
        for k, weights in CONTRASTS.items()
    }
    assert values == {
        "adaptive_free": 3,
        "combined_role": 8,
        "combined_adaptive": 7,
        "interaction": 5,
    }


def test_gate():
    ref = {
        "n": 500,
        "plan": "base",
        "subset": "all",
        "decoder": "role",
        "feasible": 85,
        "cut_fail": 32,
        "complete": 185,
        "iou_ppm": 360000000,
        "f1_ppm": 370000000,
    }
    alt = {
        **ref,
        "decoder": "combined",
        "complete": 186,
        "cut_fail": 37,
        "iou_ppm": 359000000,
    }
    assert advance([alt, ref])
    for key, value in [
        ("complete", 185),
        ("cut_fail", 38),
        ("feasible", 84),
        ("iou_ppm", 358999999),
        ("f1_ppm", 368999999),
    ]:
        assert not advance([ref, {**alt, key: value}])


def test_deduplication_counts_distinct_controls():
    base = {"actions": [1], "operations": [0], "mode": [0]}
    plans = dict.fromkeys(ARMS, base)
    runs = dict.fromkeys(ARMS, 0)
    assert programs(plans, runs) == [base]
    for field in base:
        changed = {**base, field: [2]}
        v = {**plans, "local": changed}
        with pytest.raises(ValueError):
            programs(v, runs)
        assert programs(v, {**runs, "local": 1}) == [base, changed]


def test_complete_filter_keeps_different_programs():
    from transfer_assignment_prior import LEVELS, eligible

    def item(arms):
        return {"scores": {k: {"complete": int(k in arms)} for k in LEVELS}}

    assert eligible(
        {"results": [item(["adaptive"]), item([]), item(["role", "combined"])]}
    ) == [(0, "adaptive"), (2, "role"), (2, "combined")]


def test_pool_must_use_one_candidate():
    from audit_assignment_menu import ceiling, obstruction

    base = {"valid": 1, "complete": 1, "full_rule": 1, "feasible": 1, "cut_fail": 1}
    second = {**base, "feasible": 0, "cut_fail": 0}
    p = {
        "scores": {"first": base, "second": second},
        "proofs": {"second": {"radius": 11.8}},
    }
    z = ceiling([{"results": [p]}], ["first", "second"], False)
    assert z["feasible"] == 1 and z["initial_clean_feasible"] == 0
    assert obstruction(p, "first") == "ready"
    assert obstruction(p, "second") == "over10"


def test_motion_budget():
    from assignment_motion import cap

    assert cap(None) == 10.0
    assert cap(15) == 10.0
    assert cap(9.99) == 10.0
    assert cap(4.2) == pytest.approx(4.3)
    assert cap(0) == 0.1


def test_reserve_tightens_ease_only():
    from assignment_ease import minimum_motion, optimize, residual, restore, tolerance

    from tests.test_free_boundary_lengths import sample

    p, ops = sample()
    assert minimum_motion(p, ops, "plain") == minimum_motion(p, ops, "reserve")
    ops[0] = ["ease", ("b", 0), ("a", 0), 0.05]
    old = optimize(p, ops, hard=True)
    assert minimum_motion(p, ops, "replay")[0] == pytest.approx(old["radius"])
    a, _ = minimum_motion(p, ops, "plain")
    b, plan = minimum_motion(p, ops, "reserve")
    assert a <= b <= 10
    q = restore(p, plan)
    for op in ops:
        assert residual(q, op) <= tolerance(op, "reserve") + 1e-5
    assert tolerance(ops[0], "reserve") == 0.99
    assert tolerance(["gather"], "reserve") == 2.99


def test_replication_uses_unique_designs():
    from repeat_assignment_grade import METHODS, POLICIES, SEEDS, totals

    def item(hit):
        v = {
            "initial": {
                "valid": 1,
                "complete": hit,
                "full_rule": hit,
                "iou_ppm": 0,
                "f1_ppm": 0,
            }
        }
        if hit:
            v["scores"] = {
                p: {
                    k: {
                        "joint": int(k == "reserve"),
                        "verified": 1,
                        "self_pass": 1,
                        "fallback": 0,
                        "stable_cut": 1,
                        "t2": 1,
                        "lost": 0,
                    }
                    for k in METHODS
                }
                for p in POLICIES
            }
        return v

    rows = [
        {
            "motivation": int(i == 0),
            "other": int(i != 0),
            "novel": int(i >= 69),
            "runs": {s: item(int(i == 0 or (i == 2 and s == SEEDS[0]))) for s in SEEDS},
        }
        for i in range(111)
    ]
    data = totals(rows)
    u = {
        v["subset"]: v
        for v in data["assignrepeat_unique.csv"]
        if v["solver"] == "reserve" and v["policy"] == "original"
    }
    assert (u["unseen"]["joint"], u["other"]["joint"], u["novel"]["joint"]) == (2, 1, 0)
    assert u["other"]["n"] == 110
    v = [
        r
        for r in data["assignrepeat_scores.csv"]
        if r["solver"] == "reserve"
        and r["policy"] == "original"
        and r["subset"] == "unseen"
    ]
    assert [r["joint_gain"] for r in v] == [2, 1]


def test_command_identity_does_not_imply_same_drawing():
    from check_repeat_identity import compare

    a = {
        "drawing": {"status": "ok", "geometry": {"stitches": [], "panels": [1]}},
        "rules": {"original": [0]},
    }
    b = {
        "drawing": {"status": "ok", "geometry": {"stitches": [], "panels": [2]}},
        "rules": {"original": [0]},
    }
    assert compare(a, a)["same_program"] == 1
    assert compare(a, b)["same_commands"] == 1 and compare(a, b)["same_program"] == 0
