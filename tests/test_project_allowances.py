import pytest

from experiments.structure import project_allowances as s


def test_preserve_cached_solution():
    codes = {key: [0] for key in s.METHODS}
    codes["program"] = [["ease", 1, 0.15]]
    codes["open"] = codes["program"]
    codes["anonymous"] = [["ease", 1, 0.12]]
    codes["named"] = codes["anonymous"]
    entry = {"solutions": {"mode": "a", "program": "b", "equal": "a"}}
    out = {"owners": s.owners(codes), "fresh": {"anonymous": "c"}}
    x = s.resolve(entry, codes, out)
    assert x["named"] == x["anonymous"] == "c"
    assert x["direction"] == x["mode"] == x["equal"] == "a"
    assert x["open"] == x["program"] == "b"
    out["owners"]["named"] = "mode"
    with pytest.raises(ValueError, match="Wrong solve cache"):
        s.resolve(entry, codes, out)
