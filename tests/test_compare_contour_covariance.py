import numpy as np
import pytest
from compare_contour_covariance import addresses, breakdown, contrast, reason
from contour_covariance import fit, prior, solve
from grade_contour_covariance import gate


def test_ordered_truth_separate_from_generated_order():
    a, b, c, d = [["p", i] for i in range(4)]
    v = [{"source": "gt_match", "gt": [a, b]}, {"source": "gt_match", "gt": [c, d]}]
    s = [[a, b, 1], [c, d, 1]]
    t = {
        "ops": [["gather", d, c, 1.5], ["seam_equal", a, b]],
        "bad": [0],
        "correspondence": v,
    }
    orig = addresses(s, t)
    assert orig == [([a, b], False), ([c, d], True)]
    fixed = addresses(s, {**t, "bad": [1]})
    assert contrast(orig, fixed) == {"stable": 2, "corrected": 1, "introduced": 1}
    assert contrast(orig, [(None, True), ([d, c], False)]) == {"changed": 2}
    empty = addresses(s, None)
    assert contrast(orig, empty) == {"lost": 2}
    assert contrast(empty, fixed) == {"new": 2}
    assert contrast(empty, empty) == {"absent": 2}
    with pytest.raises(ValueError):
        addresses(s, {**t, "bad": [3]})


def test_failures_partition_once():
    ok = {"valid": 1, "complete": 1, "cut_fail": 0, "over": 0}
    rows = []
    for key, z in [
        ("rejected", {"valid": 0, "complete": 0}),
        ("incomplete", {"complete": 0, "cut_fail": 1}),
        ("cut", {"cut_fail": 1, "over": 2}),
        ("length", {"over": 2}),
    ]:
        bad = {**ok, **z}
        assert reason(bad) == key
        for a, b in [(ok, bad), (bad, ok)]:
            rows.append(
                {
                    "pairs": 1,
                    "scores": {"equal": a, "full": b},
                    "changes": {"equal": {"absent": 1}},
                }
            )
    t = breakdown(rows, "equal")
    assert sum(v for k, v in t.items() if k.startswith(("loss_", "gain_"))) == 8
    assert t["absent"] == 8 and t["gain_rejected"] == t["loss_cut"] == 1


def test_gate_limits():
    ref = {"safe": 33, "clean": 2, "iou_ppm": 300000000, "f1_ppm": 250000000}
    full = {**ref, "safe": 34, "iou_ppm": 299000000}
    t = {"no_ease": ref, "full": full, "isotropic": full, "diagonal": ref}
    assert gate(t, 1)["advance"] and not gate(t, 0)["advance"]
    for k in ref:
        assert not gate(
            {**t, "full": {**full, k: ref[k] - (1000001 if k.endswith("_ppm") else 1)}},
            1,
        )["advance"]
    assert not gate({**t, "diagonal": {"safe": 35}}, 1)["advance"]


@pytest.mark.parametrize("mode", ["isotropic", "diagonal", "full"])
def test_dual_step_equals_constrained_primal(monkeypatch, mode):
    rng = np.random.default_rng(72)
    y = rng.normal(size=(5, 2)) * 20
    a, h, precision = prior(y, fit(rng.normal(size=(10, 5, 2)) * 5), mode)
    j = rng.normal(size=(4, 10))
    target = rng.normal(size=4)

    def affine(x, sys, equal, derivative=False):
        r = j @ x - target
        return (r, j) if derivative else r

    monkeypatch.setattr("contour_covariance.residual", affine)
    z, _ = solve(a, h, precision, None)
    u = np.tile(np.eye(2), (5, 1))
    kkt = np.block([[precision + j.T @ j / 9, u], [u.T, np.zeros((2, 2))]])
    exact = np.linalg.solve(kkt, np.r_[precision @ a + j.T @ target / 9, u.T @ a])
    np.testing.assert_allclose(z, exact[:-2], rtol=0, atol=1e-9)
