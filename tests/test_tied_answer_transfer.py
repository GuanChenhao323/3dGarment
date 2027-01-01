from experiments.structure.tied_answer_transfer import flags, tables


def clean():
    return {k: {"structural": 1, "bad": [], "own_bad": []} for k in ("dxf", "mesh")}


def test_independent_branches_and_predicted_check():
    assert not flags(None)["joint"]
    assert flags(clean())["retained"]
    for issue in ({"structural": 0}, {"bad": [1]}, {"own_bad": [0]}):
        r = clean()
        r["dxf"] = dict(issue) if "structural" in issue else {**r["dxf"], **issue}
        f = flags(r)
        assert f["mesh"] and not f["dxf"] and not f["retained"]


def test_new_gain_distinct_from_baseline_export_failure():
    bad = clean()
    bad["mesh"]["bad"] = [1]
    rows = [
        {
            "unseen": 1,
            "novel": 0,
            "preserved": {"aa": i, "ha": 0, "hh": 1},
            "result": {"hh": h, "ha": None, "aa": clean()},
        }
        for i, h in enumerate([None, bad])
    ]
    result = tables(rows)["tied_answer_transfer.csv"][2]
    assert (
        result["gain"] == 2 and result["new_retained"] == result["preserved_gain"] == 1
    )
