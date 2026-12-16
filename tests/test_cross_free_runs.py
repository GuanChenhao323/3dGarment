import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from cross_free_runs import ordinals, select, squeeze
from grade_free_runs import affected, changes


def test_free_run_preserves_directed_ordinal_and_partner():
    a = [FREE, OPEN, OPEN + 3, NEXT, CLOSE + 1, FREE, CLOSE, END]
    b = [FREE, FREE, OPEN, OPEN + 3, NEXT, CLOSE + 1, FREE, FREE, FREE, CLOSE, END]
    assert squeeze(a) == squeeze(b) and ordinals(a) == ordinals(b)
    flip = [FREE, OPEN + 1, OPEN + 3, *a[3:]]
    partner = [*a[:4], CLOSE, *a[5:]]
    moved = [OPEN, FREE, OPEN + 3, *a[3:]]
    for t in (flip, partner):
        assert ordinals(t) != ordinals(a)
    assert ordinals(moved) == ordinals(a) and squeeze(moved) != squeeze(a)
    plans = {
        k: {"actions": v}
        for k, v in zip(
            ("joint", "degree", "weight", "conditional", "half"),
            (a, moved, b, b, flip),
            strict=True,
        )
    }
    assert select(plans) == ("weight", 1)


def test_exclusive_instruction_counts_and_union():
    a = ["gather", 0, 1.1]
    b = ["gather", 1, 1.4]
    c = ["gather", 0, 1.4]
    assert changes([0, a, a, b], [a, b, c, b]) == {
        "seams": 4,
        "kind": 1,
        "side": 1,
        "amount": 1,
    }
    with pytest.raises(ValueError):
        changes([a], [a, b])
    s = {
        k: {"verified": 1, "joint": int(k[0] == k[1])} for k in ("aa", "ab", "ba", "bb")
    }
    assert affected(s, [("aa", "ab"), ("bb", "ba")]) == 1
    assert not affected(s, [("aa", "bb")])


def test_transition_counts_match_arms():
    from tests.test_plan_evidence_tables import read

    scores = {r["arm"]: r for r in read("free_runs_scores")}
    assert set(scores) == {"aa", "ab", "ba", "bb"}
    (summary,) = read("free_runs_summary")
    assert summary["eligible"] == 49 and summary["screened"] == 500
    for r in scores.values():
        assert r["requests"] == summary["seams"] and r["n"] == summary["eligible"]
        assert r["joint"] <= min(r["verified"], r["self_pass"], r["full_rule"])
    pairs = read("free_runs_pairs")
    assert len(pairs) == 40
    for p in pairs:
        assert p["n"] == p["higher"] + p["lower"] + p["same"] == 49
        k = p["metric"]
        diff = scores[p["arm"]][k] - scores[p["control"]][k]
        if k.endswith("_ppm"):
            assert abs(diff - p["delta_ppm"]) <= 1
        else:
            assert diff == p["higher"] - p["lower"]
            assert round(diff * 1e6 / 49) == p["delta_ppm"]
