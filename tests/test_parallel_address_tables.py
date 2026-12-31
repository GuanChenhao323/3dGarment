from tests.test_degree_forest_tables import records


def test_reference_identity_and_missingness():
    ids = {r["identity"]: r for r in records("parallel_identity")}
    assert sum(x["n"] for x in ids.values()) == 8046
    assert ids["same"]["n"] == 5433
    assert ids["different"]["n"] + ids["reversed"]["n"] == 337
    assert all(
        x["transfer"] - x["lookup"] == x["gain"] - x["loss"] for x in ids.values()
    )
    assert all(
        ids[k]["transfer"] == ids[k]["continued"] == ids[k]["lookup"] == 0
        for k in ("neither", "donor")
    )
    x = {r["method"]: r for r in records("parallel_options")}
    assert (
        x["transfer"]["correct"] - x["lookup"]["correct"]
        == sum(r["gain"] - r["loss"] for r in ids.values())
        == -18
    )


def test_nested_oracle_sets():
    rows = records("parallel_options")
    assert all(
        r["n"] == 500 and r["complete"] == 141 and r["both"] <= r["full"] for r in rows
    )
    x = {r["method"]: r for r in rows}
    assert [
        x[k]["full"]
        for k in ("lookup", "transfer", "continued", "choice", "aligned", "all")
    ] == [70, 71, 72, 75, 77, 78]
    assert x["aligned"]["both"] == 71
    assert x["all"]["both"] == 72
    gaps = records("parallel_gaps")
    assert sum(r["n"] for r in gaps) == 141 - x["aligned"]["full"]
    assert (
        sum(r[k] for r in gaps for k in ("absent", "kind", "side", "value"))
        == x["aligned"]["misses"]
    )
    assert gaps[1]["n"] == gaps[1]["kind"] == 1
