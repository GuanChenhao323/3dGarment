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
