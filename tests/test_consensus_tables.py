import csv
from pathlib import Path

from grade_bundle_consensus import gate


def rows(name):
    path = Path("reports") / f"consensus_{name}.csv"
    with path.open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_screen_agrees_with_partition():
    scores = {r["arm"]: r for r in rows("screen")}
    assert len(scores) == 7
    assert gate(scores) == {
        k: v for k, v in rows("gate")[0].items() if k != "different_sites"
    }
    for s in scores.values():
        assert s["images"] == 500 and s["matched"] == 10138
        assert s["excluded"] == scores["separate"]["excluded"] + s["new"] - s["removed"]
    audit = rows("audit")

    def count(k, **cond):
        return sum(r[k] for r in audit if all(r[f] == v for f, v in cond.items()))

    assert count("matched") == scores["program"]["matched"]
    assert count("matched", group="unavailable") + rows("support")[0][
        "matched"
    ] == count("matched")
    assert count("excluded") == scores["separate"]["excluded"]
    for k in ("new", "removed"):
        assert count(k) == scores["program"][k]
    rules = {r["arm"]: r for r in rows("rules")}
    for k, field in [("program", "after"), ("separate", "before")]:
        assert count(field, kind="gather") == rules[k]["three"]
        assert (
            count(field)
            == count("matched")
            - rules[k]["actual"]
            - rules[k]["spurious"]
            + rules[k]["three"]
        )
    program = next(r for r in rows("change") if r["arm"] == "program")
    assert count("matched", changed=1) == program["changed"] - sum(
        v for k, v in program.items() if k.endswith("_unknown")
    )
    assert (
        count("excluded", group="unavailable"),
        count("excluded", group="none_correct"),
        count("excluded", group="corrected"),
    ) == (263, 105, 13)
    assert (count("third_only"), count("third_used")) == (42, 2)


def test_rematch_and_transitions():
    from verify_bundle_consensus import ARMS, gate

    scores = {(r["stage"], r["arm"]): r for r in rows("verified")}
    assert len(scores) == 2 * len(ARMS)
    for r in scores.values():
        assert (
            r["n"]
            == 500
            == sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
        )
        assert r["joint"] <= min(r["self_pass"], r["verified"], r["full_rule"])
        assert r["verified"] <= r["strict"] <= r["t2"]
        assert r["max_um"] <= (0 if r["stage"] == "initial" else 10000)
    for r in rows("transitions"):
        arm = r["arm"]
        k = r["metric"]
        assert (
            scores["final", arm][k] - scores["initial", arm][k] == r["up"] - r["down"]
        )
    for r in rows("comparison"):
        k = r["metric"]
        t = r["stage"]
        d = scores[t, "program"][k] - scores[t, r["control"]][k]
        if k.endswith("_ppm"):
            assert abs(d - r["mean_ppm"]) <= 1
        else:
            assert d == r["higher"] - r["lower"]
            assert d * 2000 == r["mean_ppm"]
    # Confirm that the rounded public means lead to the same adoption decision.
    assert [gate({k: scores["final", k] for k in ARMS}, 1)] == rows("retention")
    base = scores["final", "no_ease"]
    assert (base["verified"], base["joint"], base["t2"]) == (114, 91, 178)


def test_local_and_garment_events():
    moved = rows("bridge")
    for k, v in (("removed", 30), ("new", 15)):
        assert sum(r["seams"] for r in moved if r["event"] == k) == v
    assert not any(r["verified_program"] or r["verified_base"] for r in moved)
    assert not any(r["complete_base"] for r in moved if r["event"] == "removed")
    (losses,) = rows("losses")
    assert losses["over"] == losses["false_gathers_on_ease"] == losses["changed"] == 3
    assert all(
        losses[k] == 2
        for k in (
            "designs",
            "both_complete",
            "unchanged",
            "same_mapping",
            "same_errors",
            "self_pass",
            "still_complete",
            "t2_fail",
        )
    )
    assert losses["cut_fail"] == losses["base_joint"] == 0
