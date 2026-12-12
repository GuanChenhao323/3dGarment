import pytest
from verify_scaled_boundaries import confirmed


def test_all_stages_must_be_written_clean_and_pass():
    v = {
        k: {"issues": [], "bad": [], "threshold_changes": 0}
        for k in ("metric", "mesh25", "mesh10")
    }
    assert confirmed(v)
    for k, stage in v.items():
        for new in (
            {"failure": "error"},
            {"issues": ["cross"]},
            {"bad": [0]},
            {"threshold_changes": 1},
        ):
            assert not confirmed({**v, k: {**stage, **new}})
    with pytest.raises(KeyError):
        confirmed({"metric": v["metric"]})
