"""Reconcile public, paired and source-stratified development counts."""

from tests.test_completed_tables import rows


def data(key):
    return rows("paired_amount_" + key)


def by_method(name):
    seq = data(name)
    result = {r["method"]: r for r in seq}
    assert len(result) == len(seq)
    return result


def check_delta(r, x, y):
    k = r["metric"]
    assert r["higher"] + r["lower"] + r["tied"] == r["n"] == x["n"] == y["n"]
    d = x[k] - y[k]
    if k.endswith("_ppm"):
        assert abs(d - r["ppm"]) <= 1
    else:
        assert abs(d * 1e6 / r["n"] - r["ppm"]) <= 0.501
    if k in ("t2", "strict", "verified", "joint", "full_rule"):
        assert d == r["higher"] - r["lower"]
    assert 0 <= r["p_ppm"] <= 1_000_000
    assert r["lo_ppm"] <= r["hi_ppm"]


def test_fixed_targets():
    t = by_method("targets")
    assert len(t) == 5
    identity = {
        v["method"]: v for v in rows("target_identity") if v["support"] == "all"
    }
    instructions = {
        v["method"]: v for v in rows("target_instructions") if v["subset"] == "all"
    }
    for m, v in t.items():
        assert v["n"] == v["ok"] == v["complete"] == 500
        assert v["matched"] == v["n_gt"] == v["n_pred"] == 14266
        assert v["joint"] <= min(v["verified"], v["full_rule"])
        assert v["verified"] <= v["t2"] == v["strict"]
        assert v["correct"] <= v["side"] <= v["kind"] <= v["matched"]
        if m != "measured":
            assert v["side"] == 14266
            assert v["correct"] == 10585 + v["gather"] + v["ease"]
    for m, other in (("original", "predicted"), ("measured", "raw")):
        for k in ("t2", "verified", "over"):
            assert identity[other][k] == t[m][k]
    for m, other in (("original", "embedded"), ("measured", "measured")):
        a = instructions[other]
        assert a["three"] == t[m]["correct"]
        for k in ("kind", "side", "full_rule"):
            assert t[m][k] == a[k]
    assert t["read_ease"]["ease"] == t["typed"]["ease"]
    assert t["read_gather"]["gather"] == t["typed"]["gather"]
    assert t["read_gather"]["ease"] == t["original"]["ease"]
    assert t["read_ease"]["gather"] == t["original"]["gather"]
    effects = data("effects")
    assert len(effects) == 65
    for r in effects:
        check_delta(r, t[r["method"]], t[r["control"]])


def test_seams_and_lineage():
    t = by_method("targets")
    seq = data("seams")
    assert len(seq) == 18
    for m in ("typed", "measured"):
        items = [r for r in seq if r["method"] == m]
        assert sum(r["n"] for r in items) == 14266
        assert sum(r["miss"] for r in items) == 14266 - t[m]["correct"]
        for k in ("gather", "ease"):
            assert sum(r["n"] - r["miss"] for r in items if r["rule"] == k) == t[m][k]
        for v in items:
            assert (
                max(v["miss_spec_over"], v["miss_decoded_over"]) <= v["miss"] <= v["n"]
            )
    strata = data("strata")
    table = {
        (r["support"], r["condition"], r["control"], r["metric"]): r for r in strata
    }
    assert len(strata) == len(table) == 112
    for (s, c, m, k), v in table.items():
        assert v["original"] - v["baseline"] == v["gain"] - v["loss"]
        assert v["gain"] + v["loss"] <= v["n"]
        if s == "all":
            assert v["baseline"] == t[m][k] and v["original"] == t["original"][k]
        else:
            for field in ("original", "baseline", "gain", "loss", "n"):
                assert (
                    v[field] + table[s, 1 - c, m, k][field]
                    == table["all", 1, m, k][field]
                )
    assert table["flagged", 0, "typed", "verified"]["n"] == 419
    assert table["raw_over", 1, "typed", "verified"]["n"] == 211


def test_pilot_denominator():
    pilot = data("smoke")
    assert len(pilot) == 6
    source = {
        r["method"]: r for r in rows("continuation_smoke") if r["support"] == "all"
    }
    for r in pilot:
        assert (
            r["n"]
            == 8
            == sum(
                r[k]
                for k in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "ok",
                    "no_match",
                )
            )
        )
        old = source[r["arm"] + "_raw"]
        for k in ("n_gt", "n_pred", "matched", "complete", "generation_rejected"):
            assert r[k] == old[k]
        assert old["matched_gather"] == old["matched_ease"] == 0
        if r["method"] == "original":
            gold = source["program_predicted"]
            for k in (
                "verified",
                "joint",
                "correct",
                "t2",
                "t1_fail",
                "over",
                "iou_ppm",
                "f1_ppm",
            ):
                assert r[k] == gold[k]


def test_training_mode():
    (fit,) = data("training")
    assert (fit["n"], fit["ease"], fit["mode_ppm"], fit["count"]) == (
        10000,
        22573,
        50000,
        4769,
    )
    t = by_method("targets")
    caps = data("caps")
    table = {(r["support"], r["method"]): r for r in caps}
    assert len(table) == len(caps) == 12
    for (s, m), v in table.items():
        for k in ("t2", "verified", "joint"):
            assert v[k] - table[s, "original"][k] == v[k + "_gain"] - v[k + "_loss"]
            assert v[k + "_gain"] + v[k + "_loss"] <= v["n"]
        if s == "all" and m != "mode":
            for k in (
                "verified",
                "joint",
                "t2",
                "over",
                "ease",
                "full_rule",
                "iou_ppm",
                "f1_ppm",
            ):
                assert v[k] == t[m][k]
        if s in ("all", "unflagged"):
            subset = table["ease" if s == "all" else "unflagged_ease", m]
            assert subset["n"] <= v["n"]
            for k in (
                "t2_gain",
                "t2_loss",
                "joint_gain",
                "joint_loss",
                "verified_gain",
                "verified_loss",
            ):
                assert subset[k] == v[k]


def test_margin_checks():
    t = by_method("targets")
    results = data("margin")
    z = {(r["support"], r["stage"], r["method"]): r for r in results}
    assert len(results) == len(z) == 12
    for (tag, stage, m), v in z.items():
        assert v["joint"] <= v["verified"] <= v["t2"] <= v["n"]
        for k in ("verified", "joint", "t2"):
            assert v[k] - z[tag, "before", m][k] == v[k + "_gain"] - v[k + "_loss"]
            assert (
                v[k] - z[tag, stage, "typed"][k] == v[k + "_better"] - v[k + "_worse"]
            )
            assert v[k + "_gain"] + v[k + "_loss"] <= v["moved"]
        if tag == "all" and stage == "before":
            assert all(
                v[k] == t[m][k]
                for k in (
                    "verified",
                    "joint",
                    "t2",
                    "over",
                    "t1_fail",
                    "iou_ppm",
                    "f1_ppm",
                )
            )
    (previous,) = rows("target_ease")
    assert previous["t2_after"] == z["all", "after", "original"]["t2"]
    assert previous["changed"] == z["all", "after", "original"]["moved"]
    (gap,) = data("boundary")
    assert gap["designs"] == z["gap", "before", "typed"]["n"]
    assert gap["swapped"] == 0 and gap["warn"] == gap["n"] == 7
    assert gap["own_um_max"] <= 3000 < gap["reference_um_min"]


def test_calibration_figure():
    from scripts.plot_paired_amounts import ROOT, figure

    assert (ROOT / "paper/paired_amounts.svg").read_text(encoding="utf8") == figure()
