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


def test_all_contact_levels_and_source_scores():
    baseline = {(r["group"], r["arm"]): r for r in records("connectivity_joint")}
    top = {(r["group"], r["arm"]): r for r in records("linked_layout_scores")}
    rows = records("connectivity_lists")
    assert len(rows) == 30
    for r in rows:
        g, k = r["group"], r["arm"]
        if (g, k) in baseline:
            assert r == baseline[g, k]
        if (g, k) in top:
            for key in ("n", "incidence", "oriented", "exact"):
                assert r[key] == top[g, k][key]
        f = [
            "n",
            "panels",
            "external_count",
            "external",
            "self_contacts",
            "incidence",
            "oriented",
            "exact",
        ]
        assert [r[j] for j in f] == sorted((r[j] for j in f), reverse=True)


def test_list_capacity_against_fixed_and_flexible_values():
    base = {(r["group"], r["arm"]): r for r in records("layout_scale_reach")}
    t = {(r["group"], r["arm"]): r for r in records("linked_layout_scores")}
    full = {(r["group"], r["mode"]): r for r in records("contact_dictionary")}
    reach = {(r["group"], r["arm"]): r for r in records("layout_scale_lists")}
    counts = {
        (r["group"], r["mode"], r["arm"]): r
        for r in records("contact_dictionary_lists")
    }
    assert len(reach) == 42 and len(counts) == 56
    for (g, mode, k), r in counts.items():
        assert r["n"] == full[g, mode]["n"]
        assert (
            r["emitted"] <= r["eligible"] <= min(r["signed"], full[g, mode]["median"])
        )
        if (g, k) in t:
            assert r["emitted"] == t[g, k]["full" if mode == "sewn" else "exact_full"]
            assert r["signed"] == t[g, k]["oriented" if mode == "sewn" else "exact"]
        if mode == "sewn":
            p = reach[g, "emitted" if k == "joint" else k]
            assert r["emitted"] == p["selected_median"]
            assert r["eligible"] >= p["available_median"]
            assert p["available_shared"] <= full[g, mode]["shared"]
            assert r["signed"] == p["selected_signed"]
    for (g, k), r in reach.items():
        if (g, k) in base:
            assert r == base[g, k]
        assert sum(v for j, v in r.items() if j.startswith("first_")) == r["n"]
        for j in ("selected", "available"):
            a = [
                r[j + "_" + m]
                for m in (
                    "signed",
                    "kind",
                    "donor",
                    "legal",
                    "separate",
                    "shared",
                    "median",
                )
            ]
            assert a == sorted(a, reverse=True)
            if k in ("linked", "permuted", "ranked"):
                assert all(
                    r[j + "_" + m] >= base[g, "emitted"][j + "_" + m]
                    for m in ("signed", "kind", "donor", "shared", "median")
                )
        assert r["first_switch"] == r["available_shared"] - r["selected_shared"]
        assert r["first_amount"] == r["selected_shared"] - r["selected_median"]
