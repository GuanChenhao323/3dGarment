"""Audit the optional text experiment from the aggregate reports."""

from tests.test_completed_tables import rows

R = {(x["support"], x["method"]): x for x in rows("amount_text_scores")}


def test_text_coverage():
    for r, n, encoded in zip(
        rows("amount_text_coverage"), [10000, 388], [7556, 337], strict=True
    ):
        assert (
            r["n"]
            == n
            == sum(
                r[k]
                for k in (
                    "eligible",
                    "missing",
                    "ambiguous",
                    "excluded",
                    "mismatch",
                    "missing_text",
                    "explicit",
                )
            )
        )
        assert r["eligible"] == encoded == r["encoded"]
    assert R["available", "caption"]["n"] == 337
    for group in ("missing", "missing_target"):
        x = R[group, "caption"]
        assert {**x, "method": "shift"} == R[group, "shift"]


def test_text_control():
    assert len(R) == 65
    for x in rows("contact_amount_scores"):
        if x["method"] == "learned":
            ref = R[x["support"], "learned"]
            assert all(x[k] == v for k, v in ref.items() if k in x)
            assert ref["post_hits"] == x["target"] - x["target_bad"]
    for (group, m), r in R.items():
        assert (
            r["n"]
            == r["valid"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            + r["solver_failed"]
        )
        assert (
            max(r["raw_hits"], r["post_hits"])
            <= r["target"]
            == R[group, "learned"]["target"]
        )
        if group == "all":
            assert r["n"] == 388 and r["target"] == 480
            for k in ("n", "verified", "t2", "target", "post_hits", "raw_hits", "over"):
                assert r[k] == R["available", m][k] + R["missing", m][k]


def test_text_pairing():
    for r in rows("amount_text_moves"):
        a, b = [R[r["support"], r[t]] for t in ("method", "base")]
        k = r["metric"]
        assert r["higher"] + r["lower"] + r["tied"] == r["n"]
        if not k.endswith("_ppm"):
            assert r["total"] == a[k] - b[k]
            assert r["mean_micro"] == round(r["total"] * 1e6 / r["n"])
        if k in {"verified", "t2"}:
            assert r["higher"] - r["lower"] == r["total"]
        if k == "over" and r["paired"] == a["valid"] == b["valid"]:
            assert r["total"] == r["introduced"] - r["repaired"]
