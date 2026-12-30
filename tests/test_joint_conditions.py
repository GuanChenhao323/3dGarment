from experiments.structure import draw_joint_conditions as drawing
from experiments.structure import grade_joint_conditions as grade


def test_reuse_matches_whole_drawing_and_commands():
    d = {"status": "ok", "geometry": {"x": 4}}

    def entry(c, x):
        return {
            "drawing": {"status": "ok", "geometry": {"x": x}},
            "rules": {"a": [c]},
            "solutions": {"a": {"answer": c}},
        }

    tags = ["coupled_image", "coupled_mode", "coupled_equal"]
    old = {
        "owners": {k: k for k in tags},
        "drawings": {k: entry(i, 4 + i) for i, k in enumerate(tags)},
    }
    hist = {"same": 0, "h": entry(3, 4), "a": entry(4, 8)}
    cache = drawing.cached(d, hist, old)
    assert list(cache["rules"].values()) == [[0], [3]]

    def missing(draw, rules):
        assert rules == {"new": [4]}
        return {"new": {"answer": 9}}

    out = drawing.prior.exe.legacy.transfer(
        d, cache, {"old": [3], "new": [4]}, project=missing
    )
    assert out["computed"] == 1 and out["solutions"] == {
        "old": {"answer": 3},
        "new": {"answer": 9},
    }


def test_design_gate_has_four_cohorts(monkeypatch):
    def paired(pop, keys, diff):
        return [{"metric": k, "lo": 0} for k in keys]

    monkeypatch.setattr(grade.prior.comparison, "paired", paired)
    outcomes = {
        k: {s: dict.fromkeys(grade.METRICS, 0) for s in ("raw", "final")}
        for k in (*grade.ARMS, "free")
    }
    rows = [
        {
            "unseen": j < 111,
            "novel": j < 42,
            "focus": j < 27,
            "same": 1,
            "changed": 0,
            "redrawn": 0,
            "computed": 0,
            "peak_um": 0,
            "scores": outcomes,
        }
        for j in range(500)
    ]
    out = grade.tables(rows)
    assert len(out["joint_timing_scores.csv"]) == 44
    assert len(out["joint_timing_pairs.csv"]) == 408
    assert out["joint_timing_gate.csv"][0]["advance"] == 0
