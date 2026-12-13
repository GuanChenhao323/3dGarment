import pytest
from predict_gather_span import ARMS, predict, project
from predict_stitch_program import read


def test_rejection_and_cache(tmp_path):
    entry = {"status": "limit"}
    orig = {"independent": {"drawing": entry}}
    drawings, rules = predict(None, None, None, None, None, entry, None, orig)
    f = tmp_path / "x.json"
    project((f, {"rank": 1}, drawings, rules))
    for m in ARMS:
        assert read(f)[m]["solutions"]["independent"]["status"] == "generation_rejected"
    with pytest.raises(ValueError):
        project((f, {"rank": 2}, drawings, rules))
