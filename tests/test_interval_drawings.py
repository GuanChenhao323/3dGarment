import pytest
from draw_interval_programs import ALL, READERS, project
from summarize_interval_programs import trace


def test_reuse_does_not_cross_design_drafts(monkeypatch):
    calls = []

    def solve(d, r):
        calls.append(d["id"])
        return {"independent": {"status": "ok"}}

    monkeypatch.setattr("draw_interval_programs.solve", solve)
    old = {
        "drawings": [{"status": "ok", "id": i} for i in range(2)],
        "entries": [{"draft": i, "rules": [0]} for i in range(2)],
        "runs": {s: {"original": i % 2, "mode": i % 2} for i, s in enumerate(ALL)},
    }
    commands = {
        "original": [0],
        "mode": [0],
        **{k: [["gather", 0, 1.4]] for k in READERS},
    }
    commands["median"] = [0]
    blind = {"runs": {"typed_" + s: commands for s in ALL}}
    result = project(old, blind)
    assert calls == [0, 1] and len(result["fresh"]) == 2
    assert result["runs"][ALL[0]] == result["runs"][ALL[-1]]
    assert result["runs"][ALL[1]]["median"] == 1
    commands["original"] = []
    with pytest.raises(ValueError):
        project(old, blind)


def test_first_failure_partitions_and_preserves_ordered_transitions():
    row = {
        "valid": 1,
        "complete": 1,
        "full_rule": 1,
        "self_pass": 1,
        "t1_fail": 0,
        "verified": 1,
    }
    cases = [
        (
            "gain",
            {"joint": {**row, "complete": 0}, "original": {**row, "full_rule": 0}},
        ),
        ("gain", {"joint": row, "original": {**row, "t1_fail": 1, "verified": 0}}),
    ]
    a, b, *others = trace(cases)
    assert a["passed"] == a["missing"] == b["cut"] == b["wrong"] == 1
    assert all(v["n"] == 0 for v in others)
