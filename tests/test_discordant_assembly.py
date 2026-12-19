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
