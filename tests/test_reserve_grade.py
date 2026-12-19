import pytest
from grade_receiver_reserve import promote


@pytest.mark.parametrize(
    "key,value",
    [("joint", 11), ("iou_ppm", 499999), ("f1_ppm", 499999), ("t1_fail", 1)],
)
def test_promotion(key, value):
    z = [
        {
            "policy": "emitted_contour",
            "mode": k,
            "joint": n,
            "iou_ppm": 1000000,
            "f1_ppm": 1000000,
            "t1_fail": 0,
        }
        for k, n in (("original", 11), ("tight", 10), ("reserve", 12))
    ]
    assert promote(z)
    z[-1][key] = value
    assert not promote(z)
