import pytest
from trace_boundary_edits import update, variants

from tests.test_free_boundary_lengths import sample


def test_target_reference_is_not_overwritten_by_prediction():
    p, ops = sample()
    target = ["gather", ("b", 0), ("a", 0), 1.28]
    ref = [["gather", ("b", 0), ("a", 0), 1.30]]
    _, entries = variants(p, [target, ops[1]])
    assert entries["predicted"][1][0][3] == pytest.approx(1.28 * 1.05)
    assert entries["measured"][1][0][3] == pytest.approx(1.30 * 1.05)
    i, after = update(ref, target)
    assert i == 0 and after[0][3] == pytest.approx(1.30 * 1.05) and ref[0][3] == 1.30
    assert update(ref, ["gather", target[2], target[1], 1.30])[0] is None
