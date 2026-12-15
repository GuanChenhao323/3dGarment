import pytest
from paired_endpoint import N, cohort, locked, paired
from predict_stitch_program import digest
from score_stitch_program import METHODS, blank

from tests.test_decode_paired_development import cases


def test_full_cohort():
    inputs = {"split": "test", "max_new_tokens": 8192, "cases": cases(N)}
    cohort(inputs, "test", 2000)
    with pytest.raises(ValueError):
        cohort(inputs, "val", 2000)
    with pytest.raises(ValueError):
        cohort(inputs, "test", 500)
    for k in ("design_id", "garment_id", "images", "rank"):
        changed = cases(N)
        changed[-1][k] = changed[0][k]
        with pytest.raises(ValueError):
            cohort({**inputs, "cases": changed}, "test", 2000)


def test_metadata_cannot_redirect(tmp_path):
    f = tmp_path / "reservation.json"
    f.write_text('{"n":2000}')
    sha = digest(f)
    assert locked(f, sha) == {"n": 2000}
    f.write_text('{"n":500}')
    with pytest.raises(ValueError):
        locked(f, sha)


def table():
    rows = []
    for rank in range(1, 6):
        for arm, methods in METHODS.items():
            for m in methods:
                r = blank(rank, arm, m)
                if rank != 5:
                    passes = int(
                        (arm == "program" and m == "predicted" and rank in (1, 2, 4))
                        or (arm == "geometry" and (m == "equal" or rank in (3, 4)))
                    )
                    r.update(
                        status="ok",
                        matched=1,
                        n_gt=1,
                        n_pred=1,
                        complete=1,
                        strict=passes,
                        t2=passes,
                    )
                rows.append(r)
    return rows


def test_pairing_keeps_rejections_and_uses_raw_control():
    _, result = paired(table()[::-1], 5)
    assert result["pass"] == {"program_predicted": 3, "geometry_raw": 2}
    assert result["exact"]["n10"] == 2 and result["exact"]["n01"] == 1
    assert result["difference"]["estimate"] == pytest.approx(0.2)
    assert result["difference"]["n_boot"] == 2000


def test_incomplete_or_impossible_outcomes():
    rows = table()
    for broken in (rows[:-1], rows + rows[:1], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError):
            paired(broken, 5)
    for field, value in [
        ("status", "no_match"),
        ("solver_failed", 1),
        ("t0_fail", 1),
        ("t2", None),
        ("t2", 2),
        ("matched", 0),
    ]:
        rows = table()
        next(r for r in rows if r["t2"])[field] = value
        with pytest.raises(ValueError):
            paired(rows, 5)
