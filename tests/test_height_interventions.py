"""Test intervention masks and projection with independent geometry and labels."""

import pytest

from experiments.structure import height_interventions as h
from tests.test_height_pipeline import gather_case


def test_mixed_sites_and_tolerance():
    edges = [(("a", j), ("b", j)) for j in range(3)]
    truth = {key: ("gather", key[1], 1.25, 100) for key in edges}
    ops = [
        ["gather", *reversed(k), r]
        for k, r in zip(edges, (1.26, 1.30, 1.25), strict=True)
    ]
    ops[2][1:3] = edges[2]
    trace = {
        "oracle": [["gather", *reversed(k), 1.25] for k in edges],
        "correspondence": [{"source": "gt_match", "gt": k} for k in edges],
    }
    sites, changes = h.split(edges, ops, truth, trace)
    assert sites == ["keep", "amount", "role"]
    assert changes["role"][:2] == ops[:2] and changes["role"][2] == trace["oracle"][2]
    assert changes["amount"][1] == trace["oracle"][1] and changes["amount"][2] == ops[2]
    assert changes["both"] == [ops[0], *trace["oracle"][1:]]
    assert changes["exact"] == trace["oracle"]
    trace["correspondence"][1]["source"] = "unmatched"
    with pytest.raises(ValueError, match="one-to-one"):
        h.split(edges, ops, truth, trace)


def test_attachment_cannot_repair_the_wrong_geometry():
    hist, entry, ref = gather_case(0)
    scores = {"original": hist["predicted"], "raw": hist["raw"]}
    proof = h.simulate(entry, "height", "predicted", ref, scores)
    assert proof["sites"] == ["role"]
    assert scores["attach"]["full_rule"] == 1
    assert scores["attach"]["joint"] == scores["amount"]["joint"] == 0
    assert (
        scores["role"]["joint"]
        == scores["both"]["joint"]
        == scores["exact"]["joint"]
        == 1
    )
    assert scores["exact"]["peak_um"] == 0


def test_incomplete_design_is_not_dropped_or_relabeled():
    missing = dict.fromkeys(h.FIELDS, 0)
    missing["generation_rejected"] = 1
    record = {
        "input": {"draw_supervision": "key"},
        "unseen": 1,
        "novel": 0,
        "group": [1],
        "scores": {"direct": {"raw": missing, "mode": missing}},
    }
    r = h.evaluate("direct", None, [{}, record], record["input"])
    assert r["category"] == "incomplete"
    assert all(r["scores"][k] == missing for k in h.POLICIES)


def test_interaction_and_priority(monkeypatch):
    monkeypatch.setattr(h, "SUPPORT", {"all": 8})
    rows = []
    for i in range(8):
        statistics = {m: dict.fromkeys(h.FIELDS, 0) for m in h.POLICIES}
        for m, v in statistics.items():
            v.update(
                valid=1,
                complete=1,
                matched=2,
                iou_ppm=800000,
                f1_ppm=900000,
                joint=int(m in ("both", "exact")),
            )
        rows.append(
            {
                "group": i,
                "scores": statistics,
                "proof": {"sites": ["role", "amount"]},
                "category": "mixed",
            }
        )
    out = h.tables("height", rows)
    effects = {v["metric"]: v for v in out["height_intervention_pairs.csv"]}
    assert (
        effects["interaction"]["net"] == 8
        and effects["interaction"]["delta"] == 1000000
    )
    assert out["height_intervention_gate.csv"][0]["focus"] == "mixed"
    for r in rows:
        r["scores"]["exact"]["iou_ppm"] -= 2001
    assert (
        h.tables("height", rows)["height_intervention_gate.csv"][0]["focus"]
        == "protection"
    )
