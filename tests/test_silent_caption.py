import numpy as np
import pytest
from plan_silent_caption import scores


def test_identical_null_and_negative_control():
    j = [1.0, 2.0, 3.0]
    s = [3.0, 2.0, 1.0]
    v = scores(j, s, s, s, False)
    for k in ("joint", "transfer", "placebo"):
        np.testing.assert_array_equal(v[k], j)
    with pytest.raises(ValueError):
        scores(j, s, j, s, False)
    with pytest.raises(ValueError):
        scores(j, s, s, [1], True)


def test_add_only_the_within_model_difference():
    j = np.array([9.0, 11.0, 7.0])
    c = np.array([2.0, 3.0, 1.0])
    v = scores(j, c + 1, c, c + 3, True)
    np.testing.assert_array_equal(v["transfer"], j - 1)
    np.testing.assert_array_equal(v["placebo"], j + 2)
    w = scores(j, c + 21, c + 20, c + 23, True)
    for k in ("transfer", "placebo"):
        np.testing.assert_array_equal(v[k], w[k])


def test_information_decomposition_and_oracle_union():
    from grade_silent_caption import diagnostic

    def row(j, s, c, t, h):
        return {
            "scores": {
                k: {"incidence": v}
                for k, v in zip(
                    ("joint", "silent", "caption", "transfer"),
                    (j, s, c, t),
                    strict=True,
                )
            },
            "cache": h,
        }

    d = diagnostic(
        [
            row(0, 0, 1, 0, 0),
            row(0, 1, 1, 0, 0),
            row(1, 0, 1, 0, 0),
            row(0, 0, 0, 0, 1),
            row(0, 0, 0, 0, 0),
        ]
    )
    assert d["direct_rescue"] == d["training_rescue"] == d["cache_loss_direct"] == 1
    assert d["joint_or_caption"] == 3
    assert d["union"] == 4 and d["miss_all"] == 1


def test_transfer_requires_both_controls_and_disjoint_strata():
    from grade_silent_caption import decision

    s = {
        (g, m): {"incidence": n, "exact": 10}
        for g in ("all", "boundary", "novel")
        for m, n in zip(
            ("joint", "caption", "transfer", "placebo"), (9, 10, 15, 14), strict=True
        )
    }
    assert decision(s)["draw"]
    s["all", "caption"]["incidence"] += 1
    assert not decision(s)["draw"]
    s["all", "caption"]["incidence"] -= 1
    s["boundary", "transfer"]["incidence"] = 8
    assert not decision(s)["draw"]
