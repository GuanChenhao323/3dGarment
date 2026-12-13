import pytest
from assist_seam_grade import far, publish


def test_immutable_and_clean(tmp_path):
    f = tmp_path / "case_034.json"
    assert far(tmp_path, 50)
    publish(f, {"ok": 1})
    assert not far(tmp_path, 50)
    publish(f, {"ok": 1})
    with pytest.raises(ValueError):
        publish(f, {"ok": 2})
    assert list(tmp_path.iterdir()) == [f]
