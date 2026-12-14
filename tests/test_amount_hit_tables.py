"""Check published decision, garment and action comparisons without private data."""

from scripts.plot_amount_hits import ROOT, figure
from tests.test_completed_tables import rows


def table(name):
    data = rows("amount_hits_" + name)
    result = {(r["support"], r["method"]): r for r in data}
    assert len(result) == len(data)
    return result


def test_baseline_and_cohorts():
    scores = table("results")
    assert len(scores) == 56
    for row in rows("amount_quantiles_scores") + rows("amount_quantiles_trace"):
        if row["method"] == "learned":
            v = scores[row.get("support", "all"), "learned"]
            assert all(v[k] == x for k, x in row.items())
    for (tag, m), v in scores.items():
        assert v["n"] == v["valid"] + v["generation_rejected"]
        assert v["relation_rejected"] == v["solver_failed"] == 0
        assert v["exact_verified"] <= v["verified"] <= v["strict"] <= v["t2"]
        assert v["strict"] <= v["complete"] <= v["valid"]
        assert v["request"] <= v["role"] <= v["seams"]
        assert v["correct_post"] <= min(v["projected"], v["role"])
        for a, b in (("request", "closed"), ("closed", "projected")):
            assert v[b] == v[a] + v[b + "_gain"] - v[b + "_loss"]
        if tag == "all":
            assert (v["n"], v["generation_rejected"], v["seams"], v["role"]) == (
                388,
                17,
                648,
                480,
            )
            for partition in (("seen", "unseen"), ("none", "modal", "other")):
                for k in (
                    "n",
                    "valid",
                    "verified",
                    "exact_verified",
                    "complete",
                    "request",
                    "switched",
                    "projected",
                    "role",
                    "seams",
                    "t2",
                    "strict",
                ):
                    assert v[k] == sum(scores[t, m][k] for t in partition)
    assert scores["all", "learned"]["switched"] == 0
    inv = rows("amount_hits_invariant")
    assert len(inv) == 7
    for v in inv:
        assert v["n"] == scores["invariant", v["method"]]["n"] == 36
        assert 0 <= v["clean"] <= v["directed"] <= 36
        assert 0 <= v["hits"] <= 257
        assert v["bad"] >= 257 - v["hits"]


def test_paired_garments():
    scores = table("results")
    pairs = rows("amount_hits_paired")
    assert len(pairs) == 8 * 9 * 11
    for v in pairs:
        t, k = v["support"], v["metric"]
        a, b = (scores[t, v[j]] for j in ("method", "control"))
        assert v["higher"] + v["lower"] + v["tied"] == v["n"] == a["n"] == b["n"]
        diff = a[k] - b[k]
        if k.endswith("_ppm"):
            assert abs(v["ppm"] - diff) <= 1
        else:
            assert abs(v["ppm"] - diff * 1e6 / v["n"]) <= 0.501
            if k in ("t2", "verified", "exact_verified", "complete", "strict"):
                assert diff == v["higher"] - v["lower"]


def check_delta(v, a, b):
    assert a["seams"] == b["seams"] == v["seams"]
    assert a["designs"] == b["designs"] == v["designs"]
    k = v["metric"]
    if k in ("hits", "modal_calls"):
        delta = (a[k] - b[k]) * 1e6 / v["seams"]
    else:
        field = "mae_um" if k == "mae" else k + "_ppm"
        delta = a[field] - b[field]
    assert abs(v["delta"] - delta) <= 1
    assert v["lo"] <= v["hi"]


def test_readout_and_mask_pairs():
    readouts = table("readouts")
    scores = table("results")
    assert len(readouts) == 24
    for (tag, m), v in readouts.items():
        assert v["n"] == 388
        assert (v["designs"], v["seams"]) == {
            "other_gather": (130, 480),
            "modal": (45, 90),
        }[tag]
        assert abs(v["observed_ppm"] - 1e6 * v["hits"] / v["seams"]) <= 0.501
        if tag == "other_gather" and ("all", m) in scores:
            d = scores["all", m]
            assert (v["hits"], v["mae_um"]) == (d["request"], d["mae_um"])
    for source, paired, n in (("readouts", "cluster", 100), ("mask", "mask_pairs", 18)):
        data = table(source)
        pairs = rows("amount_hits_" + paired)
        assert len(pairs) == n
        for v in pairs:
            check_delta(
                v, data[v["support"], v["method"]], data[v["support"], v["control"]]
            )


def test_matched_actions():
    data, masks, readouts = table("actions"), table("mask"), table("readouts")
    assert len(data) == 16 and len(masks) == 9
    for (tag, m), v in data.items():
        assert v["n"] == 388
        assert v["seams"] == {"train": 2053, "val": 1930}.get(tag, 480)
        assert abs(v["rate_ppm"] - v["hits"] * 1e6 / v["seams"]) <= 0.501
        if tag == "matched_blind":
            assert all(
                v[k] == readouts["other_gather", m][k]
                for k in ("hits", "mae_um", "designs", "seams")
            )
        if m == "cells_law" and tag != "matched_teacher":
            mask = masks["blind" if tag == "matched_blind" else tag, m]
            assert all(
                v[k] == mask[k]
                for k in ("hits", "all_pass", "mae_um", "seams", "designs")
            )
    pairs = rows("amount_hits_action_pairs")
    assert len(pairs) == 8
    for v in pairs:
        m = v["method"]
        a, b = data["matched_teacher", m], data["matched_blind", m]
        check_delta(v, a, b)
        if v["metric"] == "hits":
            assert a["hits"] - b["hits"] == v["higher"] - v["lower"]


def test_public_figure():
    assert (ROOT / "paper/amount_hits.svg").read_text(encoding="utf8") == figure()
