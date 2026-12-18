from types import SimpleNamespace

import numpy as np
import pytest
from draw_paired_strict import contract, lengths, source
from grade_paired_strict import FIELDS, restore_graph
from summarize_paired_strict import gate, tables, validate

from sewable.core.constraints import Constraint, ConstraintGraph

A = ("a", 0)
B = ("b", 0)


def test_contract_is_panel_uniform():
    p = np.array([[10.0, 1.0], [8.0, -2.0], [0.0, 9.0]])
    v = p + np.array([[8.0, -12.0], [2.0, 0.0], [1.0, 1.0]])
    q = np.array(contract(p, v.tolist(), 10))
    np.testing.assert_allclose(q - p, (v - p) / 2)
    assert np.abs(q - p).sum(axis=1).max() == 10
    assert contract(p, v.tolist(), 40) == v.tolist()


@pytest.mark.parametrize(
    "typ,a,b,floor,factor",
    [
        ("seam_equal", A, B, False, 1),
        ("ease", A, B, False, 1.2),
        ("ease", B, A, True, 1),
        ("gather", B, A, True, 1 / 1.2),
        ("gather", A, B, False, 1.2),
    ],
)
def test_lengths(typ, a, b, floor, factor):
    op = [typ, a, b] + ([0.2] if typ == "ease" else [1.2] if typ == "gather" else [])
    x, y = lengths(90, 110, op, floor)
    assert x / y == pytest.approx(factor)
    assert x * y == pytest.approx(90 * 110)
    assert source("procedure_floor") == "procedure"
    assert source("ease_floor") == "emitted"


def test_transfer_keeps_reference_donor():
    g = ConstraintGraph()
    g.add(Constraint("gather", {"a": B, "b": A, "r": 1.5}, "derived", id="s"))
    p = SimpleNamespace(stitches=[SimpleNamespace(a=("z", 1), b=("w", 2))])
    links = [
        {
            "stitch": 0,
            "source": "gt_match",
            "type": "gather",
            "gt": [A, B],
            "gt_constraint": "s",
        }
    ]
    op = restore_graph(p, links, g).constraints[0]
    assert op.args == {"a": ("w", 2), "b": ("z", 1), "r": 1.5}
    links[0]["source"] = "declared"
    with pytest.raises(ValueError, match="Model"):
        restore_graph(p, links, g)


def test_unmatched_is_not_a_true_equality():
    p = SimpleNamespace(stitches=[SimpleNamespace(a=A, b=B)])
    links = [{"stitch": 0, "source": "unmatched", "type": "seam_equal", "gt": None}]
    r = restore_graph(p, links, ConstraintGraph()).constraints[0]
    assert r.meta["intent_missing"] and r.meta["source"] == "unmatched"


def test_gate_respects_both_rates_and_cost():
    rows = [
        {"metric": k, "delta_ppm": 4000, "lo_ppm": 100} for k in ("clean", "fixed_t2")
    ]
    a = {"iou_ppm": 300000000, "f1_ppm": 300000000, "cut": 10}
    assert gate(a, a, rows, 40)["advantage"]
    assert not gate({**a, "cut": 11}, a, rows, 40)["advantage"]
    assert not gate({**a, "iou_ppm": 297499999}, a, rows, 40)["advantage"]
    rows[1].update(delta_ppm=0, lo_ppm=-500)
    assert not gate(a, a, rows, 40)["advantage"]


def test_rejection_and_coverage():
    z = {**dict.fromkeys(FIELDS, 0), "targets": 20, "rejected": 1}
    validate(z)
    with pytest.raises(ValueError, match="Credit"):
        validate({**z, "clean": 1})
    with pytest.raises(ValueError, match="match|Match"):
        validate({**z, "rejected": 0, "matched": 1})
    with pytest.raises(ValueError, match="ranks"):
        tables([])
