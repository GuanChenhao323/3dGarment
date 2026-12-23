import pytest

from experiments.structure import grade_visual_cross as s


def test_design_vs_seam_selection():
    scores = {p: {m: dict.fromkeys(s.FIELDS, 0) for m in s.src.ARMS} for p in s.SETS}
    scores["vision"]["cells"]["kind"] = 1
    scores["mean"]["shift"]["amount"] = 1
    proofs = {m: [1, 4, 1] for m in s.src.ARMS}
    proofs["cells"] = [3, 1, 1]
    proofs["shift"] = [4, 4, 4]
    z = s.bounds(scores, proofs, [1, 4, 2])
    assert z["shared_seams"] == 1 and z["rescued_seams"] == 1
    partial = s.bounds(scores, proofs, [1, 4, 1])
    assert partial["shared_seams"] == 2 and partial["rescued_seams"] == 1
    assert partial["recovered_kind"] == 0
    assert z["cells_rescued"] == 1 and z["vision_rescued"] == 0
    assert z["seam_kind"] == 0 and z["recovered_kind"] == 1
    assert z["own_kind"] == z["layout_kind"] == z["reader_kind"] == 0
    assert z["cross_kind"] == 1 and z["cross_amount"] == 0
    with pytest.raises(ValueError):
        s.bounds(scores, proofs, [1, 4])


def test_thresholds():
    cells = {
        t: {
            (p, m): {"amount": 70, "exact": 180, "cap": 0}
            for p in s.SETS
            for m in s.src.ARMS
        }
        for t in ("all", "unseen", "novel")
    }
    limits = {"novel": {"recovered_kind": 4}, "all": {"cross_amount": 76}}
    z = cells["all"]["product", "product"]
    z.update(amount=75, exact=175)
    assert s.gate(cells, limits)["interaction"] == 1
    cells["all"]["square", "square"]["amount"] = 75
    assert not s.gate(cells, limits)["interaction"]
    cells["novel"]["product", "product"]["amount"] -= 1
    assert not s.gate(cells, limits)["product"] and s.gate(cells, limits)["localize"]
    assert not s.gate(cells, limits)["shared"]


def test_missing_layout_misses_all_scores():
    fail = {"ids": [], "ops": {m: [] for m in s.src.ARMS}}
    z = s.generate(fail, None, None, None, None, None)
    assert not any(v for r in z.values() for v in r.values())
