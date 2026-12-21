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


def test_assignment_funnel_and_projection_controls():
    counts = read("inverse_ports")
    stages = read("inverse_port_solves")
    summaries = read("inverse_limits")
    for scope, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        c = {r["stage"]: int(r["n"]) for r in counts if r["scope"] == scope}
        assert len(c) == 6 and sum(c.values()) == n
        s = next(v for v in summaries if v["scope"] == scope)
        assert c["membership"] + c["partners"] == int(s["wired"])
        assert sum(
            int(s[k])
            for k in (
                "free",
                "fixed",
                "closure",
                "coupled",
                "passed",
                "residual",
                "cut",
                "other",
            )
        ) == int(s["wired"])
        for method in ("declared", "equal"):
            w = [r for r in stages if r["scope"] == scope and r["method"] == method]
            assert len(w) == 2 and all(int(r["n"]) == c[r["stage"]] for r in w)
            assert all(int(r["exclusive"]) == 0 for r in w)
            assert sum(int(r["verified"]) for r in w) == int(s["passed"])
    s = next(v for v in summaries if v["scope"] == "all")
    assert sum(int(s[k]) for k in ("free", "fixed", "closure", "coupled")) == 99
    assert sum(int(r["prior"]) for r in counts if r["scope"] == "all") == 115


def test_motion_union_and_losses():
    for k, n in (("all", 110), ("inside", 11)):
        rows = {r["method"]: r for r in read("short_wiring") if r["scope"] == k}
        assert len(rows) == 5
        for r in rows.values():
            assert int(r["n"]) == n
            assert (
                int(r["verified"])
                == 3 + int(r["gain"]) - int(r["loss"])
                <= int(r["union"])
            )
        assert rows["chosen"]["verified"] == rows["chosen"]["union"] == "4"
        assert rows["chosen"]["loss"] == "0"
