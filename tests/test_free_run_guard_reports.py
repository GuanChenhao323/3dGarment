from tests.test_boundary_beam_reports import read


def test_initial_fit_accounting():
    r = read("free_run_guard")
    for row in r:
        assert sum(
            int(row[k]) for k in ("pass", "initial", "final", "degenerate")
        ) == int(row["requested"])
        assert row["initial"] == row["both"] == row["turn45"]
        assert int(row["refinement_changes"]) == int(row["final"]) == 0
    for row in read("free_run_stages"):
        if row["method"] == "geometry" and row["subset"] in ("all", "edges"):
            a = next(
                x for x in r if x["subset"] == row["subset"] and x["kind"] == "all"
            )
            assert a["initial"] == row["guard"] and a["requested"] == row["requested"]
