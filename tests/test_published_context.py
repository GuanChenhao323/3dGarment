"""Check the published signed and fixed geometric screens against each other."""

import csv
from pathlib import Path


def read(name):
    with (
        Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    ).open() as file:
        return list(csv.DictReader(file))


def summary(name, tag="all"):
    return {r["arm"]: r for r in read(name) if r["support"] == tag}


def test_matched_denominators():
    for tag, n in (("all", 500), ("unseen", 111)):
        totals = summary("context_scores", tag)
        assert len(totals) == 6
        for arm, r in totals.items():
            assert int(r["n"]) == n
            split = [
                z
                for z in read("context_families")
                if z["support"] == tag and z["arm"] == arm
            ]
            assert len(split) == 4
            for z in split:
                assert sum(
                    int(z[k]) for k in ("family", "side", "amount", "ok")
                ) == int(z["targets"])
            for k in ("targets", "predicted"):
                assert sum(int(z[k]) for z in split) == int(r["matched"])
            assert sum(int(z["ok"]) for z in split) == int(r["hits"])
            assert sum(int(z["gain"]) - int(z["loss"]) for z in split) == int(
                summary("context_allocation", tag)[arm]["net"]
            )
            assert (
                next(z["ok"] for z in split if z["kind"] == "nonmodal")
                == r["other_hits"]
            )
        for arm, d in summary("priority_scores", tag).items():
            if arm in totals:
                assert all(
                    d[k] == totals[arm][k]
                    for k in (
                        "other_hits",
                        "other_match",
                        "matched",
                        "hits",
                        "program",
                        "complete",
                        "side_hits",
                        "family_hits",
                    )
                )
            assert (
                int(d["other_hits"])
                <= int(d["other_side"])
                <= int(d["other_family"])
                <= int(d["other_match"])
            )
            assert int(d["other_gain"]) - int(d["other_loss"]) == int(
                d["other_hits"]
            ) - int(totals["joint"]["other_hits"])


def test_transition_counts():
    for tag in ("all", "unseen", "complete"):
        for kind in ("seam_equal", "ease", "default", "nonmodal"):
            x = [
                z
                for z in read("context_transitions")
                if z["support"] == tag and z["kind"] == kind
            ]
            y = {
                z["arm"]: z
                for z in read("context_families")
                if z["support"] == tag and z["kind"] == kind
            }
            assert len(x) == 4
            for row in x:
                assert row["n"] == y["typed"][row["typed"]]
                assert int(row["n"]) == sum(
                    int(row[k]) for k in ("family", "side", "amount", "ok")
                )
            for k in ("family", "side", "amount", "ok"):
                assert sum(int(row[k]) for row in x) == int(y["joint"][k])
    previous = next(
        z
        for z in read("context_transitions")
        if z["kind"] == "nonmodal" and z["typed"] == "amount" and z["support"] == "all"
    )
    p = summary("priority_scores")["priority"]
    assert previous["family"] == p["regressed"] == "275"
    assert [
        int(p[k]) for k in ("family_restored", "direction_restored", "request_restored")
    ] == [206, 206, 13]


def test_decision_and_old_control():
    t = summary("priority_scores")
    old = {r["method"]: r for r in read("number_scores") if r["support"] == "all"}
    for method, base in (("typed", "median"), ("position", "frequency")):
        assert t[method]["program"] == old[base]["full_rule"]
        assert t[method]["hits"] == old[base]["hits"]
    assert int(t["priority"]["other_hits"]) == int(t["joint"]["other_hits"]) + 30
    assert t["priority"]["program"] == "96" and t["position"]["program"] == "97"
    (gate,) = read("priority_gate")
    assert gate["family_gate"] == gate["hit_gate"] == "1"
    assert gate["execute_priority"] == gate["execute_locked"] == "0"
    assert all(
        r["program"] == "0"
        for r in read("context_signed")
        if r["support"] == "type_fail"
    )


def test_joint_execution_and_replayed_controls():
    rows = read("context_execution_scores")
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        scores = {r["method"]: r for r in rows if r["support"] == tag}
        assert set(scores) == {"typed", "position", "frequency", "plan"}
        if tag != "novel":
            old = {r["method"]: r for r in read("number_scores") if r["support"] == tag}
            for method, base in (("typed", "median"), ("position", "frequency")):
                assert scores[method] == {**old[base], "method": method}
        for arm, r in scores.items():
            assert int(r["n"]) == int(r["valid"]) == n
            assert int(r["joint"]) <= min(
                int(r[k]) for k in ("verified", "self_pass", "strict", "full_rule")
            )
            assert int(r["full_rule"]) <= int(r["complete"])
            assert int(r["peak_um"]) <= 10000
            if tag != "novel":
                trial = "priority_scores" if arm == "position" else "context_scores"
                start = summary(trial, tag)[arm]
                assert r["full_rule"] == start["program"]
                assert all(r[k] == start[k] for k in ("complete", "matched", "hits"))
            if tag != "all":
                assert r["joint"] == r["verified"] == "0"
    all_scores = {r["method"]: r for r in rows if r["support"] == "all"}
    pairs = [r for r in read("context_execution_pairs") if r["metric"] == "joint"]
    assert len(pairs) == 4
    for r in pairs:
        delta = int(all_scores[r["method"]]["joint"]) - int(
            all_scores[r["control"]]["joint"]
        )
        assert delta == int(r["higher"]) - int(r["lower"])
        assert delta * 2000 == int(r["delta_ppm"])
        assert int(r["lo_ppm"]) <= 0 <= int(r["hi_ppm"])
        assert int(r["group_lo"]) <= 0 <= int(r["group_hi"])
    assert [r["adopt"] for r in read("context_execution_gate")] == ["0", "0"]


def test_loss_attribution_against_position():
    bins = read("context_intersections")
    scores = {
        r["method"]: r
        for r in read("context_execution_scores")
        if r["support"] == "all"
    }
    for name in ("frequency", "plan"):
        pairs = [r for r in bins if r["method"] == name]
        assert sum(int(r["n"]) for r in pairs) == 500
        keys = ("verified", "full_rule", "self_pass")
        for arm, side in (("position", "old_"), (name, "new_")):
            for k in (*keys, "joint"):
                fields = keys if k == "joint" else [k]
                assert sum(
                    int(r["n"])
                    for r in pairs
                    if all(r[side + t] == "1" for t in fields)
                ) == int(scores[arm][k])
        losses = [
            r
            for r in pairs
            if all(r["old_" + k] == "1" for k in keys)
            and any(r["new_" + k] == "0" for k in keys)
        ]
        assert all(r["new_self_pass"] == "1" for r in losses)
        if name == "frequency":
            assert sum(int(r["n"]) for r in losses) == 4
            assert all(
                r["new_verified"] == "1" and r["new_full_rule"] == "0" for r in losses
            )
        else:
            assert sum(int(r["n"]) for r in losses) == 3
            assert all(r["new_verified"] == "0" for r in losses)
