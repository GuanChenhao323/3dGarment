from experiments.structure.plot_conditional_drawings import ROOT, figure, read


def test_outcomes_and_fallback():
    assert figure() == (ROOT / "paper/conditional_drawings.svg").read_text(
        encoding="utf8"
    )
    for r in read("condition_vertices"):
        assert sum(int(v) for k, v in r.items() if k.startswith("proposal_")) == int(
            r["n"]
        )
        assert sum(
            int(r[k]) for k in ("wrong", "unmatched", "geometry_fail", "rescued")
        ) == int(r["proposal_ok"])
        assert int(r["max_peak_um"]) <= 10000
        if r["support"] == "all":
            assert int(r["joint"]) == 84 + int(r["rescued"])
            if r["method"] in ("PP", "MP", "EP", "JJ", "FF"):
                assert int(r["within"]) == 84


def test_reader_coverage():
    rows = {r["method"]: r for r in read("residual_gathers") if r["support"] == "all"}
    for r in rows.values():
        assert (r["n"], r["active"], r["with_gathers"]) == ("500", "284", "354")
        assert int(r["eligible"]) == 6 + int(r["new_eligible"]) - int(
            r["lost_eligible"]
        )
    assert rows["joint"]["full_rule"] == "90" and rows["program"]["full_rule"] == "92"
