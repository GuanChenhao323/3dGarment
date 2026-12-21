import pytest

from experiments.structure import solve_visual_seam_votes as s


def test_cross_method_cache():
    codes = {key: [0] for key in s.METHODS}
    codes["pooled"] = [["ease", 1, 0.01]]
    codes["shift"] = codes["pooled"]
    own = s.owners(codes)
    saved = {"solutions": {"mode": {"status": "ok"}}}
    record = {"owners": own, "fresh": {"pooled": {"status": "failed"}}}
    v = s.resolve(saved, codes, record)
    assert v["mode"] == v["frequency"] == saved["solutions"]["mode"]
    assert v["pooled"] == v["shift"] == record["fresh"]["pooled"]
    codes["shift"] = [["ease", 1, 0.010001]]
    with pytest.raises(ValueError):
        s.resolve(saved, codes, record)
