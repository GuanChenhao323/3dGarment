import pytest

pytest.importorskip("torch")
from solve_stitch_vertex import DRAW, RULES, crossed


def test_crossed_rules_share_identical_input_and_keep_failures():
    row = {"rules": {"program": [0], "measured": [0]}}
    row.update(
        {m: {"status": "ok", "geometry": {"stitches": [1], "label": m}} for m in DRAW}
    )
    row["measured"] = {"status": "generation_rejected"}
    calls = []

    def solver(obj, rules):
        assert rules is row["rules"]
        calls.append(obj["label"])
        return {m: {"status": "ok"} for m in RULES}

    out = crossed(row, solver)
    assert calls == ["prefix", "paired", "program"]
    assert all(v["status"] == "generation_rejected" for v in out["measured"].values())
    row["program"]["geometry"]["stitches"] = [2]
    with pytest.raises(ValueError):
        crossed(row, solver)
