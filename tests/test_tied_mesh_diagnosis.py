from experiments.structure.tied_mesh_diagnosis import MODES, summarize


def test_arm_occurrences_and_added_cases_are_separate():
    rows = [
        {
            "arm": a,
            "new": i == 2,
            "scores": {
                k: {"original": 1, "retained": int(k == "program")} for k in MODES
            },
        }
        for i, a in enumerate(("hh", "aa", "aa"))
    ]
    out = summarize(rows)
    assert [r["n"] for r in out if r["mode"] == "standard"] == [3, 2, 1]
    for r in out:
        assert r["original"] == r["n"]
        assert r["retained"] == r["n"] * int(r["mode"] == "program")
