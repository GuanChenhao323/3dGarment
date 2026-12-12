import pytest

pytest.importorskip("torch")
from evaluate_measured_distribution import ROLES, policy, tables


def test_agreeing_roles_still_need_measured_ratio():
    d = {"rank": 1, "status": "ok", "geometry": {"stitches": [None]}}
    codes = [["gather", 0, 1.10]]
    r = {"rank": 1, "status": "ok", "program": codes, "measured": codes}
    assert policy(d, r) == "solve"
    assert policy(d, dict(r, measured=[["ease", 1, 0.05]])) == "equal_count"
    with pytest.raises(ValueError):
        policy(d, dict(r, measured=[]))
    with pytest.raises(ValueError):
        policy(d, dict(r, rank=2))
    assert (
        policy({"rank": 1, "status": "bad"}, {"rank": 1, "status": "bad"}) == "failed"
    )


def test_paired_signs_and_failure_denominator():
    v = {
        "valid": 1,
        "matched": 2,
        "complete": 1,
        "over": 0,
        "fixed": 1,
        "harmed": 0,
        "t1_fail": 0,
        "t2": 1,
        "strict": 1,
        "verified": 1,
        "exact_verified": 1,
        "post_complete": 1,
        "lost": 0,
        "reassigned": 0,
        "cd_um": 20,
        "iou_ppm": 850000,
        "f1_ppm": 900000,
    }
    z = dict.fromkeys(v, 0)
    w = dict(v, over=1, t2=0, strict=0, verified=0, exact_verified=0, fixed=0)
    roles = {k: dict.fromkeys(ROLES, 0) for k in ("program", "measured")}
    g = {
        "rank": 1,
        "cluster": "a",
        "unseen": 0,
        "labels": ["other", "ordinary"],
        "roles": roles,
        "equal_count": w,
        "measured": w,
        "median_count": v,
        "bad": {"equal_count": [0], "measured": [0], "median_count": []},
    }
    fail = {
        "rank": 2,
        "cluster": "b",
        "unseen": 1,
        "labels": [],
        "roles": roles,
        "equal_count": z,
        "measured": z,
        "median_count": z,
        "bad": {"equal_count": [], "measured": [], "median_count": []},
    }
    result = tables([g, fail])
    assert result["summary"][2]["iou_ppm"] == 425000
    assert result["summary"][2]["cd_um"] == 20
    assert result["summary"][-1]["cd_um"] == ""
    first = result["contrasts"][0]
    assert first["method"] == "median_count" and first["control"] == "measured"
    assert first["higher"] == 1 and first["tied"] == 1
    assert result["seams"][0]["fixed"] == 1
