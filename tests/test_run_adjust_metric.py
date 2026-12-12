import pytest
import run_adjust_metric as a


def test_failures_count():
    d = {"rank": 1, "status": "limit"}
    x = a.decode(1, d, d)
    assert all(
        s["generation_rejected"] == 1 and s["valid"] == 0 for s in a.summarize([x])
    )
    with pytest.raises(ValueError):
        a.decode(2, d, d)
    x["program"]["iteration"] = 1
    with pytest.raises(ValueError):
        a.summarize([x])
