import pytest

from experiments.structure import audit_reader_paths as a


def test_incomplete_release_is_not_read(tmp_path, monkeypatch):
    def forbid(*args):
        pytest.fail("Partial archive read")

    monkeypatch.setattr(a, "read", forbid)
    monkeypatch.setattr(a, "digest", forbid)
    (tmp_path / "graded.json").touch()
    with pytest.raises(ValueError):
        a.load(tmp_path, None, "0" * 64)


def test_exact_sign_and_ties():
    rows = [{"metric": "t2", "path": "total", "higher": 5, "lower": 1, "n": 10}]
    exact = {"n": 10, "n10": 5, "n01": 1, "p_exact": 14 / 64}
    assert a.crosscheck(rows, exact) == 14 / 64
    with pytest.raises(ValueError):
        a.crosscheck(rows, {**exact, "n01": 5, "n10": 1})
