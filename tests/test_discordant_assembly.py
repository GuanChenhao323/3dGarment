import pytest
from discordant_assembly import FIELDS, tables, winners


def test_selection_uses_both_directions_and_both_conversions():
    stage = {"structural": True, "bad": [], "own_bad": []}
    good = {"joint": 1, "dxf": stage, "mesh": stage}
    a, b = "program_emitted", "program_procedure"
    rows = [{a: good, b: good}] * 71 + [{a: good}] * 5 + [{b: good}] * 2 + [{}] * 422
    assert winners(iter(rows)) == {
        **dict.fromkeys(range(72, 77), "emitted"),
        77: "procedure",
        78: "procedure",
    }
    rows[72] = {a: {**good, "mesh": {**stage, "bad": [1]}}}
    with pytest.raises(ValueError, match="sets differ"):
        winners(rows)


def test_paired_difference_and_incomplete_handling():
    def state(n):
        return {**dict.fromkeys(FIELDS, n), "converged": 1}

    rows = [
        {
            "previous": True,
            "winner": "emitted",
            "emitted": state(3),
            "procedure": state(21),
        },
        {
            "previous": False,
            "winner": "procedure",
            "emitted": state(5),
            "procedure": state(2),
        },
        {
            "previous": False,
            "winner": "emitted",
            "emitted": state(0),
            "procedure": None,
        },
    ]
    out = tables(rows)
    v = {
        (r["cohort"], r["first"]): r
        for r in out["discordant_differences.csv"]
        if r["metric"] == "f239_remote"
    }
    assert v["all", "verified"]["paired"] == 2
    assert v["all", "verified"]["median_difference"] == -10.5
    assert v["additional", "verified"]["lower"] == 1
    assert v["additional", "emitted"]["higher"] == 1
    assert v["additional", "emitted"]["n"] == 2
    c = {(r["cohort"], r["method"]): r for r in out["discordant_assembly.csv"]}
    assert c["additional", "verified"]["clear_and_converged"] == 1
    assert c["all", "unverified"]["complete"] == 2
    assert c["all", "unverified"]["n"] == 3


def test_component_maximum_and_threshold():
    import numpy as np
    from audit_assembly_height import classify

    parts = [np.array([0, 1]), np.array([2])]
    assert classify(parts, np.array([-100.0, 1.0, 1.0]), 1.0) == "neither"
    assert classify(parts, np.array([-100.0, 0.0, 1.0]), 1.0) == "partial"
    assert classify(parts, np.array([-100.0, 0.0, 0.0]), 1.0) == "whole"


def test_bad_address_summary_and_ties():
    from discordant_seams import affected

    assert affected(
        [1, 2], {1: 5, 2: 7, 3: 2}, {1: (0.4, 0.6), 2: (0.2, 0.8), 3: (0.4, 1.0)}
    ) == {"largest": 1, "residual": 6000, "mean_gap": 300, "max_gap": 800}
    with pytest.raises(ValueError, match="Incomplete mapping"):
        affected([2], {1: 5}, {1: (0.4, 0.6)})


def test_final_values_and_cohorts():
    from plot_contour_audit import ROOT, read
    from plot_discordant_assembly import figure
    from trace_discordant_strain import FRAMES

    assert (ROOT / "paper/discordant_assembly.svg").read_text(
        encoding="utf8"
    ) == figure()
    pairs = {
        (r["cohort"], r["first"], r["metric"]): r
        for r in read("discordant_differences")
    }
    assert len(pairs) == 44
    heights = {
        (r["cohort"], r["stage"], r["method"]): r for r in read("assembly_height")
    }
    assert len(heights) == 12
    for tag, n in (("all", 7), ("additional", 6)):
        frames = [r for r in read("strain_frames") if r["cohort"] == tag]
        assert [int(r["frame"]) for r in frames] == FRAMES
        for row in frames:
            assert sum(int(row[k]) for k in ("lower", "equal", "higher")) == n
            assert (
                sum(int(row[k]) for k in ("both_below", "one_below", "neither_below"))
                == n
            )
        ending = pairs[tag, "emitted", "strain95_ppm"]
        for k in ("lower", "equal", "higher"):
            assert ending[k] == frames[-1][k]
        assert float(ending["median_difference"]) == float(
            frames[-1]["median_delta_ppm"]
        )
        for frame, stage in [(frames[4], "f40"), (frames[-1], "final")]:
            assert 2 * int(frame["both_below"]) + int(frame["one_below"]) == sum(
                int(heights[tag, stage, arm]["whole"])
                for arm in ("verified", "unverified")
            )
        for r in read("discordant_seams"):
            if r["cohort"] == tag:
                assert int(r["eligible"]) == sum(
                    int(r[k]) for k in ("lower", "tie", "higher")
                )
                assert int(r["eligible"]) + int(r["missing"]) <= n
                assert int(r["largest"]) <= int(r["eligible"])


def test_source_control_counts_by_saved_cohort():
    from discordant_references import tables
    from plot_contour_audit import read

    def position(end):
        return {"f40": "neither", "final": end}

    good = {"converged": 1, "f239_remote": 0}
    cases = [
        {
            "previous": False,
            "state": good,
            "generated": position("whole"),
            "source": position("partial"),
        },
        {
            "previous": False,
            "state": None,
            "generated": position("whole"),
            "source": None,
        },
        {
            "previous": True,
            "state": good,
            "generated": position("neither"),
            "source": position("neither"),
        },
    ]
    records = tables(cases)["discordant_references.csv"]
    assert (
        records[1]["n"] == 3
        and records[1]["completed"] == 2
        and records[1]["source_partial"] == 1
    )
    assert records[1]["shared_whole"] == 0 and records[1]["same"] == 1
    assert records[0]["same"] == 2
    scores = {(r["cohort"], r["stage"]): r for r in read("discordant_references")}
    assert len(scores) == 6
    for r in read("assembly_height"):
        if r["stage"] == "start":
            continue
        p = scores[r["cohort"], r["stage"]]
        assert r["whole"] == p["generated_whole"]
        assert int(p["source_whole"]) + int(p["source_partial"]) + int(
            p["source_neither"]
        ) == int(p["completed"])
        assert int(p["shared_whole"]) <= min(
            int(p["source_whole"]), int(p["generated_whole"])
        )
    for stage in ("f40", "final"):
        for k in scores["all", stage]:
            if k in ("cohort", "stage"):
                continue
            assert int(scores["all", stage][k]) == sum(
                int(scores[cohort, stage][k]) for cohort in ("previous", "additional")
            )
