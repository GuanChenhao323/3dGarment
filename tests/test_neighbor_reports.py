from experiments.structure.evaluate_neighbors import ARMS, decision
from experiments.structure.plot_neighbors import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_paired_tables():
    scores = {
        (r["input"], r["support"], r["method"]): r for r in read("neighbor_scores")
    }
    details = {
        (r["input"], r["support"], r["method"]): r for r in read("neighbor_detail")
    }
    assert len(scores) == len(details) == 30
    for (mode, tag, m), r in scores.items():
        d = details[mode, tag, m]
        assert (
            r["n"]
            >= r["valid"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["kind"]
            >= r["direction"]
            >= r["full"]
        )
        assert r["exact"] <= r["oriented"]
        assert (
            d["absent"] + d["partner_ends"] + d["flip_ends"] + d["correct"]
            == d["total"]
        )
        assert d["wrong_panel"] <= d["wrong_partner"] <= d["same_mask"]
        assert d["panel_ends"] <= d["partner_ends"]
        assert (
            d["positions_changed"] + d["changed_with_same_mask"] == d["pairing_changed"]
        )
        if mode == "assisted":
            assert d["same_mask"] == r["incidence"] == r["valid"]
        if m not in ("bundles", "coupled") and r["valid"] == r["n"]:
            assert r["incidence"] == scores[mode, tag, ARMS[mode][0]]["incidence"]
    assert read("neighbor_gate") == [decision(scores)]
    pairs = read("neighbor_pairs")
    assert len(pairs) == 144
    for p in pairs:
        mode, tag, k = p["input"], p["support"], p["metric"]
        assert (
            p["gain"] - p["loss"]
            == scores[mode, tag, "neighbor"][k] - scores[mode, tag, p["baseline"]][k]
        )
    for name, mode in (("join_counts", "image"), ("join_assistance", "assisted")):
        for r in read(name):
            if r["method"] not in ARMS[mode] or r["method"] in (
                "marginal",
                "neighbor",
                "permuted",
            ):
                continue
            check = scores[mode, r["support"], r["method"]]
            assert all(v == r[k] for k, v in check.items() if k != "input")
    assert (ROOT / "paper" / "sewn_neighbors.svg").read_text(
        encoding="utf8"
    ) == figure()
