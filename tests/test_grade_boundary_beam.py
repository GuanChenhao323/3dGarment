import pytest

from experiments.structure import grade_boundary_beam as g


def test_pool_cannot_claim_an_unselected_panel():
    x = g.src
    plan = {
        "slots": {"a": ["line"], "b": ["line"]},
        "stitches": [[["a", 0], ["b", 0], 1]],
        "operations": [0],
    }
    opts = sorted(g.panels(plan))
    w = {"initial": [0, 1], "kept": [0, 1], "plans": [{"plan": plan}]}
    row = {"proposals": {"whole": w}, "anchor": [0, 1], "budget": 2}
    assert g.pool(row, "whole", opts) == set(opts)
    plan["slots"]["a"].append("line")
    with pytest.raises(ValueError):
        g.pool(row, "whole", opts)
    assert x.ARMS[0] == "whole"


def test_support_cannot_substitute_for_first_output():
    a = {m: {"support": 300, "first_exact": 185, "unknown": 0} for m in g.src.ARMS}
    b = {m: {"support": n} for m, n in zip(g.src.ARMS, (7, 9, 10), strict=True)}
    assert g.gate(a, b)
    a["balanced"]["first_exact"] -= 1
    assert not g.gate(a, b)
    a["balanced"]["first_exact"] += 1
    b["whole"]["support"] += 1
    assert not g.gate(a, b)
