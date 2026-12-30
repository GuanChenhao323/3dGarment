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


def test_source_projection_and_first_failures():
    records355 = records("layout_scale_reach")
    assert len(records355) == 21
    menus = {r["group"]: r for r in records("contact_fixed_menu")}
    count = {(r["group"], r["arm"]): r for r in records("command_count_scores")}
    for r in records355:
        g, k = r["group"], r["arm"]
        assert r["n"] == menus[g]["n"]
        if (g, k) in count:
            for m in ("signed", "kind", "donor", "full"):
                assert (
                    r["selected_" + ("median" if m == "full" else m)] == count[g, k][m]
                )
        assert r["available_median"] == menus[g]["bundle_full"]
        assert sum(v for m, v in r.items() if m.startswith("first_")) == r["n"]
        assert r["first_order"] == r["n"] - r["selected_signed"]
        assert r["first_roles"] == r["selected_signed"] - r["available_donor"]
        assert r["first_range"] == r["available_donor"] - r["available_shared"]
        assert r["first_switch"] == r["available_shared"] - r["selected_shared"]
        assert r["first_amount"] == r["selected_shared"] - r["selected_median"]
        assert r["first_pass"] == r["selected_median"]
