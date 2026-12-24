import pytest

from experiments.structure.grade_robust_amount import case, compare, gate, tables


def test_gate():
    v = [
        {"arm": a, "key": k, "gain": int(a == "program" and k == "joint"), "loss": 0}
        for a in ("geometry", "program")
        for k in ("full_rule", "joint")
        for _ in range(2)
    ]
    assert gate(v) == 1
    for row in v:
        row["loss"] = 1
        assert gate(v) == 0
        row["loss"] = 0
    with pytest.raises(ValueError):
        gate(v[:-1])


def test_no_solve_rejection():
    h = {"results": {"program_emitted": {"generation_rejected": 1}}}
    z = case(None, "program", None, h, None, None)
    assert not z["runs"] and not any(r["joint"] for r in z["scores"].values())
    with pytest.raises(ValueError):
        tables([])


def test_pair_signs():
    rows = [
        {"protected": {"joint": x}, "semantic": {"joint": y}}
        for x, y in [(0, 0), (1, 1), (1, 0), (1, 0), (0, 1)]
    ]
    r = compare(rows, "program", "joint", "semantic")
    assert (r["gain"], r["loss"], r["both"]) == (2, 1, 1)
