import pytest

from experiments.structure import grade_cut_route as g


def test_address_aware_diagnosis():
    a = [["s", "spike", 1, None], ["b", "self_intersection", None, None]]
    b = [["s", "spike", 2, None], ["b", "self_intersection", None, None]]
    x = g.contrast_issues(a, b)
    assert x["new"] and x["shared"] and x["new_types"] == ["spike"]
    assert not g.contrast_issues(a, a)["new"]


def test_advance_requires_retention_and_uncertainty():
    e = {
        "t1_fail": 3,
        "signed_verified": 10,
        "signed_joint": 9,
        "iou_ppm": 12000000,
        "f1_ppm": 10000000,
    }
    t = {
        "early": e,
        "pre_early": {**e, "t1_fail": 2},
        "pre_late": {**e, "t1_fail": 2, "signed_verified": 8, "signed_joint": 7},
    }

    def gate(lo):
        return g.decision(t, 20, "pre_early", "pre_late", lo)["pass"]

    assert gate(1) and not gate(0)
    t["pre_early"]["signed_joint"] = 8
    assert not gate(1)


def test_wrong_archive_fails_before_join():
    with pytest.raises(ValueError, match="blind inputs"):
        g.evaluate([{"input": ["x"]}, {}, {}], ["a", "b", "c"], {})


def test_reference_structure_overlap_counts_gains_once():
    def row(k, fail, n):
        return {
            "fail": {
                a: fail and a == k for a in ("early", "wide", "neutral", "conditioned")
            },
            "scores": {
                a: {"signed_verified": int(not fail and a == k)}
                for a in ("early", "wide")
            },
            "contour": n,
            k: {
                "new": True,
                "shared": False,
                "types": ["spike"],
                "new_types": ["spike"],
            },
        }

    rows = [row(k, True, 0) for k, m in (("early", 18), ("wide", 2)) for _ in range(m)]
    rows.extend(
        row(k, False, i) for k, m in (("early", 16), ("wide", 3)) for i in range(m)
    )
    diag, types = g.diagnoses(rows)
    assert [r["gain_overlap"] for r in diag] == [1, 1]
    assert [r["new"] for r in types] == [18, 2]
