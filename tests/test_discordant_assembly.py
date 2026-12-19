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
