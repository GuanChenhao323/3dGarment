"""Verify paired differences, movement-independent counts and supplied-target replays."""

from tests.test_contact_guidance_tables import index


def compare(prefix, pairs, n):
    t = index(prefix, "method")
    p = index(pairs, "method", "control", "metric")
    assert len(t) == (7 if n == 8 else 4)
    assert len(p) == (108 if n == 8 else 48)
    for (name,), r in t.items():
        arm, m = name.split("_")
        assert (
            r["n"]
            == n
            == sum(
                r[k]
                for k in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "no_match",
                    "ok",
                )
            )
        )
        assert (
            0
            <= r["joint"]
            <= r["verified"]
            <= r["strict"]
            <= min(r["complete"], r["t2"])
            <= n
        )
        assert r["joint"] <= min(r["full_rule"], r["own"])
        assert (
            r["other"]
            <= r["gather"]
            <= r["correct"]
            <= r["side"]
            <= r["kind"]
            <= r["matched"]
            <= min(r["n_gt"], r["n_pred"])
        )
        assert r["ease"] + r["gather"] <= r["correct"]
        if m in ("length", "procedure"):
            assert (
                sum(r[k] for k in ("sized", "named", "anonymous", "default"))
                == r["n_pred"]
            )
        for k in ("generation_rejected", "n_pred", "n_gt", "matched", "complete"):
            assert r[k] == t[arm + "_equal",][k]
    for (a, b, k), r in p.items():
        assert r["n"] == r["higher"] + r["lower"] + r["tied"] == n
        delta = t[a,][k] - t[b,][k]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 1
        else:
            assert abs(delta * 1e6 / n - r["ppm"]) <= 0.50001
            if k in ("verified", "t2", "strict", "full_rule", "own", "joint"):
                assert delta == r["higher"] - r["lower"]
    return t


def test_generated():
    tab = compare("address_generated_first", "address_generated_first_pairs", 8)
    for r in tab.values():
        assert r["generation_rejected"] == 2 and r["complete"] == 1 and r["n_gt"] == 258
        assert r["verified"] == 0


def test_targets():
    t = compare("address_targets", "address_target_pairs", 500)
    source = index("paired_amount_targets", "method")["original",]
    equal = index("target_replay", "method")["equal",]
    maximum = index("whole_instruction_capacity", "method")["address",]["maximum"]
    for (k,), v in t.items():
        assert v["n_pred"] == v["n_gt"] == v["matched"] == 14266
        assert v["complete"] == 500
        if k in ("program_length", "program_procedure"):
            assert v["full_rule"] <= maximum
    for k in (
        "t2",
        "complete",
        "matched",
        "n_gt",
        "moved",
        "repair",
        "harm",
        "t1_fail",
        "iou_ppm",
        "f1_ppm",
    ):
        assert t["program_equal",][k] == equal[k]
    for k, x in source.items():
        if k in t["program_emitted",] and k not in ("method", "joint"):
            assert t["program_emitted",][k] == x
    assert t["program_emitted",]["joint"] <= source["joint"]
