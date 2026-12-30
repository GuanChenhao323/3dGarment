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
    t = {(r["group"], r["arm"]): r for r in records("description_program_scores")}
    assert len(t) == 50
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
        if k == "joint" and not g.startswith("text_"):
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
    p = records("description_program_pairs")
    assert len(p) == len({(r["group"], r["control"], r["metric"]) for r in p}) == 96
    for r in p:
        g, m = r["group"], r["metric"]
        assert t[g, "aligned"][m] - t[g, r["control"]][m] == r["higher"] - r["lower"]
    for g in ("all", "unseen", "novel", "missing", "novel_missing"):
        for m, v in t[g, "aligned"].items():
            if m in ("arm", "group"):
                continue
            masked = v - t["text_" + g, "aligned"][m]
            for k in ("silent", "shift"):
                assert masked == t[g, k][m] - t["text_" + g, k][m]
    (gate,) = records("description_program_gate")
    a = t["all", "aligned"]
    assert gate["five"] == int(
        a["incidence"] >= 5 + max(t["all", k]["incidence"] for k in ("joint", "silent"))
    )
    assert gate["retain"] == int(
        all(
            a[m] >= max(t["all", k][m] for k in ("joint", "silent"))
            for m in ("named", "oriented", "full")
        )
    )
    assert gate["novel"] == int(
        t["novel", "aligned"]["incidence"] >= t["novel", "joint"]["incidence"]
    )
    assert gate["controls"] == int(
        a["incidence"] > max(t["all", k]["incidence"] for k in ("shuffled", "shift"))
    )
    assert (
        gate["draw"] == gate["five"] * gate["retain"] * gate["novel"] * gate["controls"]
    )
    assert gate["clear"] == int(
        all(
            r["lo"] > 0
            for r in p
            if r["group"] == "all"
            and r["control"] in ("shuffled", "silent")
            and r["metric"] == "incidence"
        )
    )
