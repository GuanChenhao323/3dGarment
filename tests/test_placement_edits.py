from experiments.structure import placement_edits as study


def test_transitions():
    edits = [
        {"allowed": i, "approvals": {"mode": j, "program": 1 - j}}
        for i in (0, 1)
        for j in (0, 1)
    ]
    assert study.transitions(edits) == dict.fromkeys(
        ("allow_gain", "allow_loss", "false_gain", "false_loss"), 1
    )
    assert all(sum(study.counts(edits, k)) == 4 for k in ("mode", "program"))


def test_gate():
    rows = [
        {
            "parent": "mode",
            "control": "mode",
            "metric": "error",
            "hi_ppm": -1000,
            "better": 5,
        },
        {
            "parent": "mode",
            "control": "mode",
            "metric": "false",
            "net": 0,
            "delta_ppm": 0,
        },
    ]
    assert study.decision(rows)["advance"] == 1
    for i, k in ((0, "hi_ppm"), (0, "better"), (1, "net"), (1, "delta_ppm")):
        changed = [r.copy() for r in rows]
        changed[i][k] = 1
        assert study.decision(changed)["advance"] == 0


def test_published_edit_effects():
    from tests.test_plan_evidence_tables import read

    v = {(r["parent"], r["method"]): r for r in read("placement_edits")}
    assert len(v) == 3 * len(study.METHODS)
    verified = {
        r["selector"]: r["verified"]
        for r in read("placement_execution")
        if r["support"] == "all" and r["selector"] == r["geometry"] == r["label"]
    }
    for (k, m), x in v.items():
        assert x["parents"] == verified[k] == study.N[k]
        assert x["scheduled"] == 500 and x["attempts"] % 4 == 0
        assert x["error"] == x["false"] + x["miss"]
        assert 0 <= x["miss"] <= x["allowed"]
        assert 0 <= x["false"] <= x["attempts"] - x["allowed"] - x["zero"] - x["cut"]
        assert x["allowed"] == v[k, "reject"]["miss"]
        assert v[k, "plain"]["miss"] >= v[k, "program"]["miss"]
        assert v[k, "plain"]["false"] <= v[k, "program"]["false"]
    pairs = read("placement_edit_pairs")
    assert len(pairs) == 63 and read("placement_edit_gate") == [study.decision(pairs)]
    for x in pairs:
        k, t = x["parent"], x["metric"]
        a, b = v[k, "program"], v[k, x["control"]]
        assert a[t] - b[t] == x["net"]
        assert abs(a[t + "_ppm"] - b[t + "_ppm"] - x["delta_ppm"]) <= 1
        assert x["better"] + x["worse"] <= study.N[k]
    for x in read("placement_edit_changes"):
        k = x["parent"]
        if x["support"] == "all":
            a, b = v[k, "program"], v[k, "mode"]
            assert x["allow_gain"] - x["allow_loss"] == b["miss"] - a["miss"]
            assert x["false_gain"] - x["false_loss"] == a["false"] - b["false"]
        else:
            assert k == "mode" and x["support"] == "attached"
            assert x["parents"] <= v[k, "program"]["parents"]


def test_edit_reasons():
    from experiments.structure.audit_placement_edits import reason

    a = ["ease", ["A", 0], ["B", 1], 0.05]
    assert reason(a, [*a[:3], 0.1])[2] == "amount"
    assert reason(a, [a[0], a[2], a[1], a[3]])[2] == "direction"
    assert reason(a, ["seam_equal", a[1], a[2]])[2] == "kind"
