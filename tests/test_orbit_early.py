import pytest
from orbit_early import outcome, tables


@pytest.mark.parametrize(
    "same,pinned,v,success", [(1, 1, 1, 1), (1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 0, 0)]
)
def test_old_addresses_required(same, pinned, v, success):
    z = {"verified": v, "joint": 0, "t1_fail": 0, "t2": 1, "valid": 1, "complete": 1}
    res = outcome(z, same, pinned, {"within": 1})
    assert res["retained"] == success
    row = {"early": res, "late": dict(res, retained=0), "blocked": 1, "move_um": 17510}
    result = tables([row])["oearly_scores.csv"]
    assert (
        result[1]["gain"] == success
        and result[1]["peak_um"] == 17510
        and result[0]["peak_um"] == 0
    )


def test_ease_projection():
    import torch
    from draw_closed_lengths import factors
    from orbit_early import early_goal
    from train_closed_lengths import project

    lengths = torch.tensor([[105.0, 100.0], [80.0, 100.0], [100.0, 125.0], [0.0, 0.0]])
    legacy = [0, ["gather", 0, 1.25], ["gather", 1, 1.1], 0]
    assert torch.equal(early_goal(lengths, legacy), project(lengths, factors(legacy)))
    ease = [["ease", s, 0.1] for s in (0, 0, 1, 1)]
    z = early_goal(lengths, ease)
    assert torch.equal(z[0], lengths[0]) and torch.equal(z[3], lengths[3])
    assert z[1].tolist() == [90.0, 90.0]
    assert z[2, 1].item() == pytest.approx(1.1 * z[2, 0].item())
    assert z[2, 0].item() == pytest.approx((100 + 125 * 1.1) / (1 + 1.1**2))
