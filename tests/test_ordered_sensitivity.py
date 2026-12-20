from ordered_drawings import FIELDS, E, G, P
from ordered_sensitivity import blank
from plot_contour_audit import ROOT, read
from plot_ordered_drawings import figure


def test_only_equal_marks_are_visible_to_assignment():
    data = ({"a": 3, "b": 2}, [(("a", 0), ("b", 1), 1)])
    rows = blank(data)
    assert len(rows) == 1
    assert {node[-1] for node in rows[0].values()} == {
        None,
        ("seam_equal", False, None, None),
    }


def test_disagreement_partition():
    full = {r["method"]: r for r in read("ordered_drawings") if r["subset"] == "all"}
    for z in read("ordered_costs"):
        r = full[z["method"]]
        assert int(z["structural_only"]) == int(r["exact_full"]) - int(
            r["exact_and_map"]
        )
        assert (
            int(z["same_panels"])
            <= int(z["program_tie"])
            <= int(z["structure_tie"])
            <= int(z["structural_only"])
        )
        for side, k, metric in (
            ("map", "full_rule", "map_only"),
            ("joint", "joint", "joint_only"),
        ):
            assert int(z[metric]) == int(r[k]) - int(r["exact_and_" + side])
            assert int(z[metric]) == sum(int(z[metric + f[4:]]) for f in FIELDS[:4])


def test_no_silent_change_of_denominators_or_conditions():
    prior = {r["method"]: r for r in read("ordered_drawings") if r["subset"] == "all"}
    results = {(r["method"], r["metric"]): r for r in read("ordered_sensitivity")}
    for (m, k), r in results.items():
        assert int(r["n"]) == 500
        assert r["eligible"] == prior[m]["exact_order"]
        assert r["original"] == prior[m][k]
        assert int(r["adjusted"]) - int(r["original"]) == int(r["gained"]) - int(
            r["lost"]
        )
        assert int(r["gained"]) + int(r["lost"]) <= int(r["eligible"])
    for r in read("ordered_sensitivity_pairs"):
        k = r["metric"]

        def delta(m, k=k):
            return int(results[m, k]["adjusted"]) - int(results[m, k]["original"])

        assert r["control"] in {P, G}
        version = r["contrast"]
        target = (
            delta(E) - delta(r["control"])
            if version == "change"
            else int(results[E, k][version]) - int(results[r["control"], k][version])
        )
        assert int(r["delta"]) == target


def test_ordered_plot_from_records():
    assert figure() == (ROOT / "paper/ordered_drawings.svg").read_text(encoding="utf8")
