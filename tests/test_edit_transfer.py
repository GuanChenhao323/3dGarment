from pathlib import Path

import pytest
import transfer_edit_readback as tr


def row(hit=1):
    return {
        "hit": hit,
        "full": 0,
        "failed": 0,
        "same": 1,
        "cut_fail": 0,
        "dxf": {"issues": 0, "ok": 1},
        "rest": {"issues": 0, "ok": 1},
    }


def test_only_clean_conversions_retain_target():
    z = row()
    assert tr.metrics(z)["retained"] == 1
    z["rest"]["ok"] = 0
    a = tr.metrics(z)
    assert a["retained"] == 0 and a["rest_lost"] == 1 and a["both_valid"] == 1
    z["rest"]["issues"] = 1
    a = tr.metrics(z)
    assert a["rest_lost"] == 0 and a["rest_failed"] == 1 and not a["both_valid"]
    z["rest"] = {"failure": "ValueError"}
    assert tr.metrics(z)["rest_failed"] == 1
    a = tr.metrics(row(0))
    assert a["dxf_gained"] == a["rest_gained"] == 1 and not a["retained"]


def test_failures_and_changed_matches_are_counted_before_export():
    for failed, same, cut, name in [
        (1, 0, 0, "solver_failed"),
        (0, 0, 0, "changed"),
        (0, 1, 1, "cut"),
    ]:
        args = {"failed": failed, "same": same, "cut_fail": cut, "hit": same, "full": 0}
        a = tr.metrics(args)
        assert a[name] == 1 and a["tested"] == a["retained"] == 0
    with pytest.raises(ValueError):
        tr.metrics(dict(row(), cut_fail=1))


def test_round_after_thresholding_and_remove_temporary_dxf(monkeypatch):
    assert tr.residual((154.50015, 100), 1.5) == {"um": 3000, "ok": 0}
    assert tr.residual((154.5, 100), 1.5) == {"um": 3000, "ok": 1}

    def fail(p, ops, path):
        Path(path).write_text("interrupted")
        raise RuntimeError

    monkeypatch.setattr(tr, "export", fail)
    monkeypatch.setattr(tr, "triangulate", lambda p, h: ({"a": 150, "b": 100}, [], 0))
    with tr.TemporaryDirectory() as directory:
        result = tr.convert(None, [], ["a", "b"], 1.5, Path(directory))
        assert not list(Path(directory).iterdir())
    assert result["dxf"] == {"failure": "RuntimeError"} and result["rest"]["ok"] == 1


def test_retention_contrast_uses_same_parent():
    scores = {k: row() for k in tr.ARMS}
    scores["read"]["dxf"]["ok"] = 0
    group = tr.tables(
        [{"rank": 116, "fresh": 1, "status": "stable", "results": scores}], True
    )["scores.csv"]
    r = next(x for x in group if x["method"] == "read" and x["metric"] == "fresh")
    assert r["retained_stored_only"] == 1 and r["retained_other_only"] == 0
