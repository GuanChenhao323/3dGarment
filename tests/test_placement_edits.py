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
