import numpy as np
import torch
from anonymous_pattern import CLOSE, END, NEXT, OPEN
from train_boundary_roles import aliases, annotate


def test_role_reversal_and_dart():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    opts = [(1, 1, 1), (1,), ((0, 1, 0),), ((2, 0, 2),)]
    tokens = np.array([OPEN, CLOSE, OPEN + 2, NEXT, CLOSE, END])
    labels = np.zeros((6, 2))
    labels[0] = [2, 0.04]
    labels[2] = [3, 0.4]
    z = {k: v for k, v, _ in annotate(keys, opts, tokens, labels)}
    assert z == {("a",): (2, 1, 4), ("b",): (3,), ("a", "a"): (2,), ("a", "b"): (3,)}


def test_aliases_preserve_parents():
    w, t = aliases([2, 1], {"a": [[0], [1], [1], [2]], "b": [[0], [1], [2], [2], [2]]})
    assert w == [3, 3]
    assert t["latent"].tolist() == [0, 1, 1, 2, 2, 2]
    for k, p in (("a", [0, 1, 1, 2]), ("b", [0, 1, 2, 2, 2])):
        assert torch.equal(torch.tensor(p)[t[k]], t["latent"])


def test_role_constraint_changes_optimum_and_preserves_direction():
    from plan_boundary_roles import RoleSearch

    keys = [("a",), ("b",), ("a", "b")]
    vocab = [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 2),)]]
    menu = [
        [0, [], [], 0],
        [1, [4], [], 4],
        [2, [], [], 0],
        [3, [3], [], 4],
        [4, [], [], 0],
        [5, [0], [0.0], 10],
        [5, [3], [0.4], 4],
    ]
    import json

    solver = RoleSearch(keys, json.loads(json.dumps(vocab)), menu)
    z = [0.0, 5.0, 0.0, 5.0, 0.0, 6.0, 5.0]
    loose = solver.solve(z, False)
    strict = solver.solve(z, True)
    assert loose["conflicts"] == 2 and loose["operations"] == [0]
    assert strict["conflicts"] == 0 and strict["operations"][0][:2] == ["gather", 0]
    assert strict["fine"] == loose["fine"] + 1
    assert strict["picks"] == loose["picks"] == [1, 1, 1]
    assert solver.solve(z, False) == loose


def test_screen_requires_multiple_controls():
    from grade_boundary_roles import decision

    s = {
        (g, m): {"incidence": 11 if m == "program" else 10, "exact": 2}
        for g in ("all", "novel")
        for m in ("program", "joint", "latent", "measured")
    }
    r = {"program": 8, "measured": 2, "program_loose": 4}
    assert not decision(s, r)["draw"]
    s["novel", "program"]["incidence"] = 13
    assert decision(s, r)["novel"]
    s["all", "joint"]["incidence"] = 12
    assert not decision(s, r)["draw"]
    r["program_loose"] = 3
    assert decision(s, r)["rule"]
    s["all", "program"]["exact"] = 1
    assert not decision(s, r)["draw"]


def test_conflict_can_change_only_instruction():
    from grade_boundary_roles import change

    v = {
        "actions": [1],
        "slots": ["a"],
        "picks": [2, 1],
        "stitches": [1],
        "operations": [0],
        "conflicts": 2,
    }
    w = {**v, "operations": [["ease", 1, 0.04]], "conflicts": 0}
    m = change(v, w)
    assert m["requests_only"] and not m["actions"] and m["affected"]


def test_fixed_role_support_is_not_just_mask_support():
    from audit_boundary_roles import Fixed, required

    keys = [("a",), ("b",), ("a", "b")]
    vocab = [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 2),)]]
    menu = [
        [0, [], [], 0],
        [1, [4], [], 4],
        [2, [], [], 0],
        [3, [3], [], 4],
        [4, [], [], 0],
        [5, [0], [0.0], 10],
    ]
    obj = {
        "meta": {},
        "panels": [{"name": k, "edges": [0] * 3, "verts": [0] * 3} for k in ("a", "b")],
        "stitches": [[["b", 0], ["a", 0], 0]],
    }
    truth = {(("a", 0), ("b", 0)): ("gather", ("b", 0), 2.0, 100.0)}
    masks, labels = required(obj, truth)
    hard = Fixed(keys, vocab, menu)
    record = hard.target(truth, masks, labels)
    assert record["structure"] and record["panel_roles"] and not record["link_roles"]
    assert record["status"] == "impossible"
    extra = Fixed(keys, vocab, menu + [[5, [3], [0.4], 4]])
    assert extra.feasible([1, 1, 1]) == "possible"
    r = extra.target(truth, masks, labels)
    assert r["status"] == "possible" and r["exact_roles"] and not r["amounts"]


def test_fixed_decoding_separates_mode_from_selection():
    from boundary_bundles import compile_actions
    from pool_boundary_roles import Conditional

    keys = [("a",), ("b",), ("a", "b")]
    vocab = [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 2),)]]
    menu = [
        [0, [], [], 0],
        [1, [4], [], 4],
        [2, [], [], 0],
        [3, [3], [], 4],
        [4, [], [], 0],
        [5, [0], [0.0], 10],
        [5, [3], [0.4], 4],
    ]
    host = {
        "picks": [1, 1, 1],
        "actions": compile_actions({k: v[1] for k, v in zip(keys, vocab, strict=True)}),
    }
    z = np.array([0.0, 5.0, 0.0, 5.0, 0.0, 6.0, 5.0])
    r = Conditional(keys, vocab, menu).fix(host, z)
    assert r["operations"][0][:2] == ["gather", 0] and r["mode"] == [0]
    q = Conditional(keys, vocab, menu[:-1]).fix(host, z[:-1])
    assert q["failure"] == "impossible" and q["mode"] == [0] and "operations" not in q


def test_failed_assignment_cannot_claim_mode():
    from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, plan
    from grade_role_pool import assess

    actions = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    _, stitches, _ = plan(actions)
    v = {
        "actions": actions,
        "stitches": stitches,
        "slots": ["a", "b"],
        "failure": "impossible",
        "mode": [0],
    }
    result = assess(v, {(("a", 0), ("b", 0)): ("seam_equal", ("a", 0), None, 22.0)})
    assert result["mode"]["full_rule"] and not result["operations"]["full_rule"]
    assert result["operations"]["target"] == 1


def test_missing_assignment_is_not_replaced():
    from draw_role_pool import requests

    stitches = [[["a", 0], ["b", 1], 0]]
    good = {
        "actions": [1],
        "stitches": stitches,
        "mode": [0],
        "operations": [["ease", 1, 0.05]],
    }
    bad = {"actions": [1], "stitches": stitches, "mode": [0], "failure": "impossible"}
    p = {"program": {"latent": bad, "shift": bad}, "measured": {"latent": good}}
    codes, missing = requests(p, stitches, [0])
    assert missing == {"program": "impossible", "shift": "impossible"}
    assert (
        set(codes) == {"measured", "equal", "separate", "mode"}
        and codes["measured"] == good["operations"]
    )


def test_execution_requires_mode_and_matched_fidelity():
    from verify_role_draw import decision

    scores = [
        {
            "method": m,
            "n": 500,
            "support": "all",
            "verified": 5,
            "iou_sum": 50000000,
            "f1_sum": 50000000,
        }
        for m in ("program", "separate")
    ]
    pairs = [
        {
            "support": "all",
            "control": m,
            "metric": "joint",
            "lo_ppm": 300,
            "graph_lo": 100,
        }
        for m in ("mode", "measured")
    ]
    assert decision(scores, pairs)["advance"] == 1
    pairs[0]["graph_lo"] = 0
    assert not decision(scores, pairs)["advance"]
    pairs[0]["graph_lo"] = 100
    scores[0]["f1_sum"] -= 2500001
    assert not decision(scores, pairs)["advance"]


def test_invalid_outline_charged_to_all_methods():
    from verify_role_draw import METHODS, evaluate

    scores, _ = evaluate({"drawing": {"status": "invalid"}}, None, 0)
    assert set(scores) == set(METHODS)
    assert all(s["generation_rejected"] and not s["verified"] for s in scores.values())


def test_geometric_recovery_can_differ_from_named():
    from trace_role_execution import METHODS, tables

    good = {
        k: 1
        for k in ("valid", "complete", "full_rule", "self_pass", "verified", "joint")
    }
    good.update(generation_rejected=0, relation_rejected=0, solver_failed=0)
    bad = {**good, "full_rule": 0, "joint": 0}
    result = tables(
        [
            (
                {**dict.fromkeys(METHODS, bad), "measured": good},
                {"program": 1, "mode": 0, "shift": 1, "measured": 0},
            )
        ]
    )
    x = result["role_flow_cross.csv"][0]
    assert (
        x["control"] == "measured"
        and x["named"] == "gain"
        and x["loss"] == 1
        and x["instruction"] == 1
    )


def test_fidelity_decomposes_zero_imputation():
    from role_fidelity import decompose

    def response(x):
        return {"valid": int(x > 0), "iou_ppm": x, "f1_ppm": x}

    rows = [
        {"program": response(a), "mode": response(b)}
        for a, b in ((0, 100), (240, 230), (0, 0), (50, 0))
    ]
    r = decompose(rows, "mode")[0]
    assert (
        r["common"] == 1
        and r["common_sum"] == 10
        and r["other_sum"] == -50
        and r["total_sum"] == -40
    )
