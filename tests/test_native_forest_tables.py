import pytest

from tests.test_plan_evidence_tables import read

COUNTS = {"all": 500, "unseen": 111, "novel": 42}
SEEDS = (1212, 1214, 1215)


def keyed(name, field="method"):
    return {
        (r["support"], r["seed"], r[field]): r for r in read("nativeforest_" + name)
    }


def test_all_attempts_preserved_and_joint_nested():
    scores = keyed("scores")
    stages = keyed("stages")
    assert len(scores) == 108 and len(stages) == 90
    for key, row in scores.items():
        support, s, m = key
        n = COUNTS[support]
        assert row["n"] == n
        assert s in SEEDS
        assert (
            sum(
                row[k]
                for k in (
                    "valid",
                    "solver_failed",
                    "relation_rejected",
                    "generation_rejected",
                )
            )
            == n
        )
        assert row["peak_um"] <= 10000
        assert (
            row["joint"]
            <= row["verified"]
            <= row["strict"]
            <= row["complete"]
            <= row["valid"]
        )
        assert row["verified"] <= row["valid"] - row["t1_fail"]
        assert row["joint"] <= min(row["full_rule"], row["self_pass"])
        if m in ("raw", "m_raw"):
            assert row["peak_um"] == row["joint"] == 0
            assert key not in stages
        else:
            f = stages[key]
            assert (
                sum(
                    f[k]
                    for k in (
                        "failed",
                        "missing",
                        "wrong",
                        "unsolved",
                        "cut",
                        "unverified",
                        "passed",
                    )
                )
                == n
            )
            assert f["passed"] == row["joint"]
            assert f["failed"] == n - row["valid"]
        if m == "declared" and row["valid"] == n:
            assert row["complete"] == row["full_rule"]


def test_pairs_and_means_count_each_design_once():
    scores = keyed("scores")
    changes = keyed("changes", "control")
    assert len(changes) == 99
    for (support, s, m), t in changes.items():
        a, b = scores[support, s, "pair"], scores[support, s, m]
        for k in ("verified", "joint", "full_rule", "t1_fail"):
            if m in ("raw", "m_raw") and k in ("joint", "full_rule"):
                continue
            up, down = t[k + "_up"], t[k + "_down"]
            assert up + down <= t["n"]
            assert up - down == a[k] - b[k]
    effects = read("nativeforest_effects")
    assert len(effects) == 186
    for t in effects:
        support, m, k = t["support"], t["control"], t["metric"]
        net = sum(
            scores[support, s, "pair"][k] - scores[support, s, m][k] for s in SEEDS
        )
        scale = 1 if k.endswith("_ppm") else 1e6 / t["n"]
        assert t["delta_ppm"] == pytest.approx(scale * net / 3, abs=1.51)
        assert t["groups"] <= t["n"] == COUNTS[support]
        if support == "all":
            assert t["groups"] == 325


def test_reference_diagnosis_and_selected_ease_cases():
    scores = keyed("scores")
    bounds = read("nativebound_radius")
    rows = read("nativeease_selected")
    assert len(bounds) == 9 and len(rows) == 32
    for z in bounds:
        s = z["seed"]
        a = scores[z["support"], s, "declared"]
        assert a["complete"] == z["complete"]
        assert a["verified"] == z["verified"]
        assert (
            z["blocked"] <= z["outside"] <= z["miss"] == z["complete"] - a["directed"]
        )
        if z["support"] == "unseen":
            assert z["tried"] + z["blocked"] == z["complete"]
            assert z["tried"] >= z["constructed"] >= z["clean"] >= z["passed"]
            (match,) = [
                r
                for r in rows
                if r["seed"] == s
                and r["method"] == "declared"
                and r["projection"] == "uniform"
            ]
            assert (match["n"], match["built"], match["joint"]) == (
                z["complete"],
                z["constructed"],
                z["passed"],
            )
    for z in rows:
        assert (
            z["unique_joint"]
            <= z["joint"]
            <= z["verified"]
            <= z["clean"]
            <= z["built"]
            <= z["n"]
        )
        if z["seed"] == "pooled":
            relevant = [
                x
                for x in rows
                if x["seed"] in SEEDS
                and x["method"] == z["method"]
                and x["projection"] == z["projection"]
            ]
            assert len(relevant) == 3
            for k in (
                "n",
                "built",
                "verified",
                "joint",
                "ease_fail",
                "other_fail",
                "full",
            ):
                assert sum(r[k] for r in relevant) == z[k]
