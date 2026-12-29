from experiments.structure.curve_crossings import MODES
from tests.test_plan_evidence_tables import read


def test_crossing_accounting():
    seq = read("curve_crossings")
    assert tuple(z["mode"] for z in seq) == MODES
    s = {z["mode"]: z for z in seq}
    splits = read("curve_crossing_overlap")
    assert sum(v["panels"] for v in splits) == 25
    for key, mode in (
        ("line", "solved_line"),
        ("ref_curve", "solved_true"),
        ("ref_vertex", "true_solved"),
    ):
        assert sum(z["panels"] * z[key] for z in splits) == s[mode]["kept"]
    for z in seq:
        assert z["panels"] == 828 and z["seams"] == 2194 and z["n"] == 42
        assert z["cross_panels"] == z["kept"] + z["introduced"]
        assert z["kept"] + z["removed"] == 25
        assert z["cross"] <= z["cut_fail"] <= 42 - z["address_cut"]
        assert z["hits"] <= z["seams"]
    assert s["true"]["bad"] == 95
    for z in read("novel_realization"):
        if z["arm"] != "coupled_declared":
            continue
        v = s["raw" if z["stage"] == "raw" else "solved"]
        assert v["cut_fail"] == z["t1_fail"] and v["address_cut"] == z["address_cut"]
        assert (
            round(v["f1_ppm"] / 42) == z["f1_ppm"]
            and v["complete"] == z["post_complete"]
        )
