from score_drape_alterations import TIMES, extract, report


def state(gap, below=0):
    v = {
        "gap_max": [gap, 7],
        "strain": [0.2, 0.01],
        "inside": 0,
        "nonlocal_pairs": 0,
        "top": -2 if below else 10,
        "min_distance": 2,
    }
    return extract({"states": {"final": v}, "static": 0}, 0, "final")


def test_gap_and_support_are_separate():
    x = state(3, 1)
    assert x["within3"] and not x["within1"] and not x["whole3"] and x["below"]
    assert not state(3.0001)["within3"]
    assert state(1)["within1"]


def test_missing_run_stays_in_denominator():
    seq = [
        {"rank": 1, "feasible": 0, "support": 0, **dict.fromkeys(TIMES, z)}
        for z in [[state(4), state(2, 1)], [state(1), None], [state(1), state(0.8)]]
    ]
    result = report(seq)
    y = next(r for r in result["closure.csv"] if r["arm"] == "edit")
    assert (
        y["requests"],
        y["designs"],
        y["failed"],
        y["within3"],
        y["closed_with_issue"],
        y["closed_without_issue"],
    ) == (3, 1, 1, 2, 1, 1)
    z = next(r for r in result["paired.csv"] if r["measure"] == "within3")
    assert (z["01"], z["11"], z["unpaired"]) == (1, 1, 1)
