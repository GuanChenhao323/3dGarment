import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_matched_model_scores_and_fixed_control():
    t = {(r["group"], r["arm"]): r for r in records("design_inventory_scores")}
    assert len(t) == 20
    original = {
        r["group"]: r for r in records("boundary_energy_scores") if r["arm"] == "joint"
    }
    signed = {(r["group"], r["arm"]): r for r in records("command_count_scores")}
    for (g, k), r in t.items():
        assert (
            r["n"] - r["failed"]
            >= r["stitches"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["counts"] >= r["kind"] >= r["donor"] >= r["full"]
        assert r["exact"] >= r["exact_kind"] >= r["exact_donor"] >= r["exact_full"]
        assert r["complete"] >= max(r["named"], r["mode_named"])
        assert r["oriented"] >= r["lookup"] >= r["lookup_exact"]
        assert r["full"] - r["lookup"] == r["better"] - r["worse"]
        assert all(r[m] >= r["exact_" + m] for m in ("kind", "donor", "full"))
        if k == "joint":
            if g in ("missing", "novel_missing"):
                assert r["incidence"] == 0
            else:
                assert all(
                    v == original[g][m] for m, v in r.items() if m in original[g]
                )
                assert all(
                    r[m] == signed[g, "emitted"][m]
                    for m in (
                        "counts",
                        "kind",
                        "donor",
                        "full",
                        "exact_kind",
                        "exact_donor",
                        "exact_full",
                    )
                )
                assert (r["lookup"], r["lookup_exact"]) == (
                    signed[g, "mode"]["full"],
                    signed[g, "mode"]["exact_full"],
                )
    p = records("design_inventory_pairs")
    assert len(p) == len({(r["group"], r["control"], r["metric"]) for r in p}) == 72
    for r in p:
        g, m = r["group"], r["metric"]
        assert t[g, "program"][m] - t[g, r["control"]][m] == r["higher"] - r["lower"]
    (gate,) = records("design_inventory_gate")
    a, j = t["all", "program"], t["all", "joint"]
    assert gate["five"] == int(a["incidence"] >= j["incidence"] + 5)
    assert gate["retain"] == int(
        a["named"] >= j["named"] and a["oriented"] >= j["oriented"]
    )
    assert gate["novel"] == int(
        t["novel", "program"]["incidence"] >= t["novel", "joint"]["incidence"]
    )
    assert gate["groups"] == int(
        a["incidence"] > max(t["all", k]["incidence"] for k in ("local", "inventory"))
    )
    assert (
        gate["draw"] == gate["five"] * gate["retain"] * gate["novel"] * gate["groups"]
    )
