import copy
import json
import sys
from pathlib import Path

import pytest

from sewable.gen.stitch_program import compact, targets
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from edge_program import ARMS, ORDERS, compile_text, encode, open_links, prompt


def sample(arm):
    g = json.loads(targets(record())[arm])
    for p in g["panels"]:
        p["place"] = [0] * 6
    return g


@pytest.mark.parametrize("arm", ARMS)
def test_lossless_both_orders(arm):
    g = sample(arm)
    before = copy.deepcopy(g)
    docs = [encode(g, arm, k) for k in ORDERS]
    assert json.loads(docs[0]) == json.loads(docs[1])
    for text, k in zip(docs, ORDERS, strict=True):
        assert compile_text(text, arm, k) == compact(g)
        with pytest.raises(ValueError):
            compile_text(text, arm, next(i for i in ORDERS if i != k))
    assert g == before
    assert prompt("dummy", docs[0])[:-1] == prompt("dummy", docs[1])[:-1]


def test_direction_closure_order_self_seam_free_edge():
    names = ["a", "b"]
    rows = [[[-1, 0], [-4, ["gather", 0, 1.3]], [-3, ["ease", 1, 0.1]], 1], [2, 0, 1]]
    ss, codes = open_links(names, rows, "program")
    assert ss == [
        [["a", 0], ["b", 0], 0],
        [["a", 3], ["a", 2], 0],
        [["b", 2], ["a", 1], 1],
    ]
    assert codes == [0, ["ease", 1, 0.1], ["gather", 0, 1.3]]


def test_plan_checks():
    for bad in (
        [[1, 0, 0]],
        [[-2, 0, 1]],
        [[-1, 1, 0]],
        [[True, 0, 0]],
        [[[-1, 0], 2, 1]],
        [[[-1, ["gather", 1, 0.2]], 1, 0]],
        [[[-4, 0], 0, 0]],
    ):
        with pytest.raises(ValueError):
            open_links(["a"], bad, "program")
    for bad in ([[1, 0, 0]], [[-1, 1, 1]], [[-1, 0, 0]], [[[-1, 0], 1, 0]]):
        with pytest.raises(ValueError):
            open_links(["a"], bad, "geometry")
    obj = json.loads(encode(sample("program"), "program", ORDERS[0]))
    obj["shapes"][0][0].pop()
    with pytest.raises(ValueError):
        compile_text(compact(obj), "program", ORDERS[0])


def test_history_never_reads_current_rules_or_future_coordinates():
    from probe_edge_history import history

    g = sample("program")
    x = json.loads(encode(g, "program", "links_first"))
    y = copy.deepcopy(x)
    y["links"][0][1][1] = 0
    a, b = list(history(x)), list(history(y))
    assert a[:2] == b[:2]
    assert a[2][0] == b[2][0] and a[2][1] != b[2][1]
    y = copy.deepcopy(x)
    y["shapes"] = []
    y["links"][0][1][1][2] = 0.13
    assert list(history(y)) == a


def test_decision_gains_are_paired_and_noop_without_variation():
    from probe_edge_history import compare, fit

    def as_row(g):
        return {
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": compact(g)}]}
            ]
        }

    plain = sample("program")
    other = copy.deepcopy(plain)
    other["relations"][0] = ["gather", 0, 1.4]
    other["stitches"][1][2] = 0
    x, y = map(as_row, (plain, other))
    baseline = compare(fit([x] * 3), y)
    assert baseline["changed"] == 0 and baseline["plain_bits"] == baseline["typed_bits"]
    res = compare(fit([x] * 12 + [y] * 9), y)
    assert (
        res["gain"] == 1 and res["harm"] == 0 and res["typed_bits"] < res["plain_bits"]
    )


def test_same_scoring_and_failure_count():
    from evaluate_edge_ablation import evaluate, identity, verify_batch, visible
    from score_stitch_program import reference, summarize

    case = {"rank": 1, "images": ["render"], "design_id": "d", "garment_id": "g"}
    assert set(visible(case)) == {"images", "messages"}
    with pytest.raises(ValueError):
        visible({**case, "names": []})
    with pytest.raises(ValueError):
        verify_batch([case], {"prefix": identity([case]), "ranks": [1], "texts": []})
    gt = reference(record())
    tables = []
    for order in ORDERS:
        rows = []
        for arm in ARMS:
            data, trace = evaluate(1, order, arm, encode(sample(arm), arm, order), gt)
            assert trace["compile_error"] is None
            rows.extend(data)
            failed, err = evaluate(2, order, arm, "", gt)
            assert err["compile_error"] and not any(x["t2"] for x in failed)
            rows.extend(failed)
        tables.append(summarize(rows, 2))
    assert tables[0] == tables[1]
    assert tables[0]["program_predicted"]["t2"] == 1
    assert tables[0]["program_predicted"]["n"] == 2
