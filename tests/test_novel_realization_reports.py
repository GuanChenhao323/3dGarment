"""Check every aggregate intervention against the unchanged autonomous reference."""

from experiments.structure import novel_realization_stats as stats
from tests.test_plan_evidence_tables import read


def results():
    rows = read("novel_realization")
    d = {(z["arm"], z["stage"]): z for z in rows}
    assert len(d) == len(rows) == 14
    return d


def test_realization_accounting():
    d = results()
    orig = {
        r["stage"]: r
        for r in read("corner_scores")
        if r["group"] == "novel" and r["arm"] == "coupled_image"
    }
    for (arm, stage), r in d.items():
        assert r["n"] == 42 == sum(r[k] for k in stats.old.COUNTS[:4])
        assert r["n"] == sum(r["first_" + k] for k in stats.FAIL)
        assert (
            r["first_passed"]
            == r["joint"]
            <= r["verified"]
            <= r["directed"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["first_incomplete"] == r["valid"] - r["complete"]
        assert r["peak_um"] <= (0 if stage == "raw" else 10000)
        if arm == "autonomous":
            for key in (
                *stats.old.COUNTS,
                "full_rule",
                "joint",
                "f1_ppm",
                "iou_ppm",
                "peak_um",
            ):
                assert r[key] == orig[stage][key]
            assert all(r[k] == -1 for k in stats.FIXED)
            continue
        assert 0 <= r["address_miss"] <= r["address_cut"] <= r["address"] <= r["valid"]
        assert r["address_cut"] - r["address_miss"] <= r["joint"]
        if arm.endswith("declared"):
            assert r["address"] == r["self_pass"]
        assert r["seams"] == d["free_declared", "raw"]["seams"]
    for k in (
        *stats.old.COUNTS,
        *stats.old.CONT,
        "address",
        "bad_address",
        "address_cut",
    ):
        assert d["free_reader", "raw"][k] == d["free_declared", "raw"][k]


def test_pair_differences():
    d = results()
    pairs = read("novel_realization_pairs")
    assert len(pairs) == 58
    for z in pairs:
        stage = z["stage"]
        metric = z["metric"]
        assert z["higher"] + z["lower"] + z["same"] == 42
        assert (
            z["higher"] - z["lower"]
            == d["coupled_declared", stage][metric] - d[z["control"], stage][metric]
        )


def test_panel_restrictions():
    d = results()
    raw = d["coupled_declared", "raw"]
    final = d["coupled_declared", "final"]
    rows = read("novel_panel_slots")
    assert len(rows) == 8
    for g in ("novel", "miss"):
        sub = {r["mode"]: r for r in rows if r["group"] == g}
        base = sub["shape"]
        if g == "novel":
            assert base["hits"] == raw["matched"]
            assert base["complete"] == raw["complete"]
            assert base["joint"] == final["joint"]
        else:
            assert base["n"] == final["address_miss"]
            assert base["joint"] == base["cut"] == 0
        assert sub["slot"]["shifted"] == 0
        prior = 0
        for k in ("shape", "size", "degree", "slot"):
            z = sub[k]
            assert z["n"] == base["n"] and z["hits"] <= base["seams"]
            assert z["complete"] == base["complete"] + z["gains"] - z["losses"]
            assert z["tied_gains"] + z["over_2mm"] <= z["gains"]
            assert z["extra_um"] >= prior
            prior = z["extra_um"]
