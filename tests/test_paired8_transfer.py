from pathlib import Path

import paired8_transfer as transfer
import pytest


def test_discretization_threshold_and_direction():
    a, b = ("left", 0), ("right", 1)
    ref = [["gather", a, b, 1.5]]
    own = [["seam_equal", a, b]]
    z = transfer.measure({a: 150, b: 97}, ref, own, [], 3)
    assert z["structural"] == 1 and z["peak_um"] == 3000
    assert z["bad"] == [] and z["own_bad"] == [0]
    r = {"joint": 1, "mesh": z, "dxf": z}
    f = transfer.flags(r)
    assert f["retained"] == 1 and not f["retained_joint"]
    bad = transfer.measure({a: 150, b: 96.99998}, ref, None, [], 0)
    assert bad["bad"] == [0] and bad["peak_um"] == 3000
    assert not transfer.flags({**r, "mesh": bad})["retained"]


def test_conversion_failure_cannot_recover():
    ok = {"structural": 1, "bad": [], "own_bad": []}
    r = {"joint": 0, "mesh": ok, "dxf": ok}
    assert transfer.flags(r)["retained_joint"] == 0
    f = transfer.flags({**r, "dxf": {"structural": 0, "exception": "Error"}})
    assert f["verified"] == f["mesh"] == 1 and f["dxf"] == f["retained"] == 0
    assert not any(transfer.flags(None).values())
    with pytest.raises(ValueError):
        transfer.measure(
            {("a", 0): float("nan")}, [["seam_equal", ["a", 0], ["a", 0]]], None, [], 0
        )


def test_dxf_cleanup_on_exception(tmp_path, monkeypatch):
    def write_failure(p, ops, path):
        Path(path).write_text("incomplete file", encoding="ascii")
        raise ValueError("readback")

    monkeypatch.setattr(transfer, "export", write_failure)
    result = transfer.convert(tmp_path, None, None, None, "dxf")
    assert result["structural"] == 0 and result["exception"] == "ValueError"
    assert list(tmp_path.iterdir()) == []
