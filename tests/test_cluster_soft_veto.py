import pytest

from experiments.structure.cluster_soft_veto import CONTROLS, FIELDS, effects, grouped


def test_normalization_and_sign():
    controls = {k: dict.fromkeys(FIELDS, 0) for k in (*CONTROLS, "soft")}
    controls["keep"]["t1_fail"] = 1
    controls["soft"]["f1_ppm"] = 50000
    first = effects(controls)
    rows = grouped([1, 1, 2], [first, first, first])
    assert len(rows) == 30
    observed = {(r["vs"], r["metric"]): r for r in rows}
    assert observed["keep", "cut_avoided"]["mean"] == 1
    assert observed["within", "f1"]["lo"] == 0.05
    assert observed["weak", "cut_avoided"]["hi"] == 0
    with pytest.raises(ValueError, match="Too few"):
        grouped([1, 1], [first, first])


def test_replicates_of_same_shape_stay_together():
    plus = [1] * 30
    minus = [-1] * 30
    zero = [0] * 30
    result = grouped(["a", "b", "a"], [plus, zero, minus])
    assert all(r["hi"] == r["lo"] == 0 for r in result)
