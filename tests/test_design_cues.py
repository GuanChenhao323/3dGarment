import numpy as np
import pytest
from probe_design_cues import counts, fit, nominate, region, train_counts


def test_region_count_conservation():
    plan = {
        ("left_ftorso",): (1, 1, 1),
        ("right_ftorso",): (1, 0, 0),
        ("skirt_panel_1",): (1, 0, 0),
        ("left_ftorso", "left_ftorso"): ((0, 1, 0),),
        ("left_ftorso", "right_ftorso"): ((2, 0, 1),),
        ("skirt_panel_1", "skirt_panel_1"): (),
        ("left_ftorso", "skirt_panel_1"): ((3, 0, 0),),
    }
    plan["left_ftorso",] = (1, 1, 1, 1)
    z = counts(plan)
    assert z[:4] == [2, 1, 1, 1] and z[20:24] == [1, 0, 0, 1]
    assert sum(z[::4]) == 3 and sum(z[3::4]) == 2
    opts = [[(), v] for v in plan.values()]
    matrix = train_counts(list(plan), opts, np.arange(1, len(plan) * 2, 2)[None, :])
    np.testing.assert_array_equal(matrix[0], z)
    assert region("sl_right_cuff_f") == "wrist"
    assert region("pant_l_cuff_skirt_b") == "ankle"
    with pytest.raises(ValueError):
        region("unknown")


def test_dual_and_primal_match_independent_ridge():
    rng = np.random.default_rng(42)
    for n in (4, 15):
        x = rng.normal(size=(n, 6))
        y = rng.normal(size=(n, 3))
        z = rng.normal(size=(2, 6))
        a = np.vstack([np.c_[x, np.ones(n)], np.c_[np.eye(6), np.zeros(6)]])
        w = np.linalg.lstsq(a, np.vstack([y, np.zeros((6, 3))]), rcond=None)[0]
        np.testing.assert_allclose(fit(x, y, z), np.c_[z, np.ones(2)] @ w)


def test_single_flag_disagreement_and_abstention():
    cats = [[0, 1], [2, 3]]
    z = np.array([0.0, 1.0, 1.0, 0.0])
    assert nominate(z, cats, [[0, 3]])["flag"] == {
        "question": 0,
        "value": 1,
        "margin": 1.0,
    }
    assert nominate(z, cats, [[0, 2], [1, 3]])["flag"] is None
    assert nominate(z, cats, [[1, 4]])["flag"]["question"] == 1
    assert nominate(np.ones(4), cats, [[1, 3]])["flag"] is None


def test_distinct_missing_count_and_missing_link():
    from audit_design_cues import audit
    from probe_design_cues import ARMS

    truth = [1, 2, 0, 0, 3, 0, 0, 1]
    offers = [[1, 1, 0, 0, 2, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0]]
    guess = {"modes": truth, "flag": {"question": 1, "value": 2, "margin": 0.5}}
    z = audit(offers, truth, [list(range(3))] * 8, dict.fromkeys(ARMS, guess))
    assert z["excluded"] == [1, 4, 7] and z["novel_values"] == [4]
    assert z["missing_panel"] == z["missing_seam"] == 1
    assert not z["vector"] and z["scores"]["both"]["correct"]
    with pytest.raises(ValueError):
        audit(offers + [truth], truth, [list(range(4))] * 8, dict.fromkeys(ARMS, guess))
