from pathlib import Path

from plot_contour_audit import read
from plot_final_requests import figure as final_figure
from plot_rooted_reader import figure


def test_stable_and_extra_targets():
    base = {
        (r["method"], r["group"]): int(r["pass"])
        for f in ("shared_seams", "agreed_local")
        for r in read(f)
    }
    for r in read("final_requests"):
        assert int(r["stable"]) == base[r["method"], r["group"]]
        assert (
            sum(int(r[k]) for k in ("stable", "swapped", "new", "different"))
            == int(r["final"])
            <= min(int(r["instruction"]), int(r["length"]))
        )
        if r["group"] in ("ease", "gather"):
            assert int(r["swapped"]) == 0
    designs = {(r["method"], r["mode"]): r for r in read("final_designs")}
    for (m, mode), r in designs.items():
        assert r["all_targets"] == designs[m, "tracked"]["all_targets"]
        assert int(r["exact_count"]) + int(r["extra"]) == int(r["all_targets"])


def test_nested_sewing_symmetry_and_levels():
    for r in read("ordered_symmetry"):
        v = [
            int(r[k])
            for k in (
                "n",
                "matched",
                "equal",
                "adjacency",
                "flip",
                "kind",
                "donor",
                "value",
                "length",
            )
        ]
        assert v == sorted(v, reverse=True)
        assert (
            int(r["target_pass"])
            <= int(r["target_equal"])
            <= int(r["target"])
            <= int(r["n"])
        )
    for r in read("rooted_scores"):
        if r["mode"] == "root" and r["kind_group"] == "all":
            groups = [
                z
                for z in read("rooted_levels")
                if z["cohort"] == r["cohort"] and z["arm"] == r["arm"]
            ]
            assert sum(int(z["matched"]) for z in groups) == int(r["match"])
            assert sum(int(z["missing"]) for z in groups) == int(r["pred"]) - int(
                r["match"]
            )


def test_figure():
    assert Path("paper/rooted_reader.svg").read_text(encoding="utf8") == figure()
    assert Path("paper/final_requests.svg").read_text(encoding="utf8") == final_figure()
