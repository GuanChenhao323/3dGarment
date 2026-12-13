import pytest
from grade_transport_span import movement, transitions


def test_motion():
    v = {"info": {"panels": 1, "max_um": 15000, "edges": [2, 0, 0], "eighths": 4}}
    w = {"info": {"panels": 1, "max_um": 0, "edges": [1, 0, 1], "eighths": 0}}
    q = movement([v, w])[0]
    assert q["changed"] == q["backtracked"] == q["reverted"] == 1
    assert q["median_um"] == 15000 and q["locked_edges"] == 1 and q["open_edges"] == 3
    with pytest.raises(ValueError):
        transitions(
            [
                {
                    "fixed": [
                        {
                            "rule": "raw",
                            "scope": "other",
                            "seams": 1,
                            "prior": 1,
                            "over": 0,
                            "fixed": 0,
                            "harmed": 0,
                        }
                    ]
                }
            ]
        )
