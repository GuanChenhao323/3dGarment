import sys
from pathlib import Path

import pytest

from tests.test_edge_program import sample
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from edge_program import ARMS, ORDERS, encode
from edge_reach import measure, summarize
from evaluate_edge_ablation import evaluate, reference


def test_denominator_paired_rule_gain_and_rejection():
    rows = []
    gt = reference(record())
    for o in ORDERS:
        for a in ARMS:
            for i in (1, 2):
                answer = (
                    encode(sample(a), a, o)
                    if i == 1 or (o == "links_first" and a == "program")
                    else ""
                )
                data, trace = evaluate(i, o, a, answer, gt)
                r = measure(o, a, data, trace, gt[0])
                rows.append(r)
                if not answer:
                    assert not r["parsed"] and not r["ceiling"] and not r["deployed"]
                else:
                    assert r["eligible"] == r["ceiling"] == r["declared"] == 1
                    assert r["raw"] == r["equal"] == 0
                    assert r["deployed"] == int(a == "program")
    report = summarize(rows, 2)
    assert report["paired"]["ceiling"]["interaction_pp"] == 50
    assert report["paired"]["deployed"]["shapes_first"] == {"gains": 1, "losses": 0}
    with pytest.raises(ValueError):
        summarize(rows[:-1], 2)
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], 2)


def test_relabeling_cannot_hide_violation():
    obj = sample("program")
    obj["relations"] = [0, 0, 0]
    gt = reference(record())
    o, a = "links_first", "program"
    data, trace = evaluate(1, o, a, encode(obj, a, o), gt)
    r = measure(o, a, data, trace, gt[0])
    assert r["over"] == 1 and r["deployed"] == 0 and r["declared"] == 1
    trace["arms"]["predicted"]["pattern"] = {}
    with pytest.raises(ValueError, match="replay"):
        measure(o, a, data, trace, gt[0])
