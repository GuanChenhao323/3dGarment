import numpy as np
import pytest
from decode_structural_frequency import corrections
from grade_structural_frequency import shifts


def test_structural_prior_partition():
    keys = [("a",), ("a", "b")]
    masks = [(), (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    seams = [(), ((0, 0, 0),), ((1, 0, 0),), ((0, 0, 0), (1, 1, 0))]
    labels = [[0, 3, 5, 1, 1], [6, 1, 2, 1]]
    v = corrections(keys, [masks, seams], labels)
    assert np.allclose(v["count"] + v["detail"], v["fine"])
    assert np.array_equal(
        np.exp(-2 * v["count"]).round(5), [0.5, 3.5, 7, 7, 1.5, 6.5, 4, 4, 1.5]
    )
    # Absent panels and panels with only free edges remain distinct.
    assert v["count"][0] != v["count"][1]
    assert v["detail"][0] == v["detail"][1] == 0
    assert v["count"][2] == v["count"][3] and v["detail"][2] < v["detail"][3]
    assert v["count"][6] == v["count"][7] and v["detail"][6] > v["detail"][7]
    assert np.isfinite(v["fine"]).all()


def test_count_changes_from_positive_and_absent_slots():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")]
    masks = [(), (1, 0, 0), (1, 1, 0), (1, 1, 1)]
    edges = [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))]
    vocab = [masks] * 3 + [edges] * 2
    a = {"slots": ["a", "b"], "picks": [1, 1, 0, 1, 0], "actions": [1], "stitches": [0]}
    b = {
        "slots": ["a", "b", "c"],
        "picks": [3, 2, 1, 2, 1],
        "actions": [1],
        "stitches": [0, 0, 0],
    }
    f = shifts(a, b, keys, vocab)
    r = shifts(b, a, keys, vocab)
    assert f["panel_add"] == r["panel_drop"] == 1
    assert f["pair_add"] == r["pair_drop"] == 1
    assert f["parallel_delta"] == -r["parallel_delta"] == 1
    assert f["degree_change"] == r["degree_change"] == 2
    assert f["birth_links"] == r["lost_links"] == 1
    with pytest.raises(ValueError):
        shifts(a, {**b, "stitches": []}, keys, vocab)
    assert not any(shifts(a, {"failure": "node_limit"}, keys, vocab).values())


def test_structural_report_recovery():
    from tests.test_plan_evidence_tables import read

    def key(r):
        return r["support"], r["arm"], r["seed"], r["method"]

    scores = {key(r): r for r in read("frequency_scores")}
    pairs = {key(r): r for r in read("frequency_pairs")}
    old = {
        (r["support"], r["method"], r["seed"]): r for r in read("typed_repeat_scores")
    }
    assert len(scores) == 72 and len(pairs) == 54
    for (support, arm, s, m), v in scores.items():
        assert (
            v["valid"] + v["reject"]
            == v["n"]
            == {"all": 500, "novel": 42, "unseen": 111}[support]
        )
        assert (
            v["exact"]
            <= v["oriented"]
            <= v["incidence"]
            <= v["both"]
            <= min(v["panels"], v["stitches"])
        )
        assert v["extra_stitches"] + v["short_stitches"] + v["stitches"] == v["valid"]
        assert v["extra_panels"] + v["short_panels"] + v["panels"] == v["valid"]
        base = scores[support, arm, s, "base"]
        if m == "base":
            a = old[support, arm, s]
            for k in ("both", "incidence", "oriented", "exact"):
                assert v[k] == a[k]
            reader = "operations" if arm == "typed" else "mode"
            assert v["named"] == a[reader + "_full_rule"]
            assert v["hits"] == a[reader + "_three"]
            continue
        p = pairs[support, arm, s, m]
        for k in ("both", "incidence", "oriented", "exact", "named"):
            assert p[k + "_up"] - p[k + "_down"] == v[k] - base[k]
        if v["reject"] == 0:
            assert (
                v["panel_signed"] - base["panel_signed"]
                == v["panel_add"] - v["panel_drop"]
            )
            assert (
                v["stitch_signed"] - base["stitch_signed"]
                == v["birth_links"] - v["lost_links"] + v["parallel_delta"]
            )
    effects = read("frequency_effects")
    assert len(effects) == 108
    for r in effects:
        g, arm, k = r["support"], r["arm"], r["metric"]
        net = sum(
            scores[g, arm, s, r["method"]][k] - scores[g, arm, s, "base"][k]
            for s in (1212, 1214, 1215)
        )
        assert r["delta_ppm"] == round(1e6 * net / (3 * r["n"]))


def test_frequency_choices_reconstruct_paired_transitions():
    from tests.test_plan_evidence_tables import read

    def group(row):
        return row["support"], row["arm"], row["seed"]

    scores = {(group(r), r["method"]): r for r in read("frequency_scores")}
    pairs = {group(r): r for r in read("frequency_pairs") if r["method"] == "count"}
    changes = read("freqaudit_changes")
    ceilings = {group(r): r for r in read("freqaudit_ceiling")}
    assert len(changes) == 90 and len(ceilings) == 18
    assert ceilings.keys() == pairs.keys()
    for key, r in ceilings.items():
        a, b = scores[key, "base"], scores[key, "count"]
        rows = {x["cause"]: x for x in changes if group(x) == key}
        assert set(rows) == {
            "panels",
            "partners",
            "multiplicity",
            "detail",
            "unchanged",
        }

        def total(k, rows=rows):
            return sum(x[k] for x in rows.values())

        assert total("cases") == r["n"] == a["n"]
        assert rows["unchanged"]["cases"] == r["n"] - b["changed"]
        for k in ("panel_abs", "panel_signed", "stitch_abs", "stitch_signed"):
            assert total(k) == b[k] - a[k]
        for k in (
            "panels",
            "stitches",
            "both",
            "incidence",
            "oriented",
            "exact",
            "named",
        ):
            assert r[k + "_base"] == a[k]
            best = r[k + "_best"]
            assert (
                max(scores[key, m][k] for m in ("base", "count", "detail", "fine"))
                <= best
                <= r["n"]
            )
            assert total(k + "_gain") - total(k + "_loss") == b[k] - a[k]
            assert a[k] + total(k + "_gain") <= best
            if k not in ("panels", "stitches"):
                assert total(k + "_gain") == pairs[key][k + "_up"]
                assert total(k + "_loss") == pairs[key][k + "_down"]
        assert (
            r["exact_best"]
            <= r["oriented_best"]
            <= r["incidence_best"]
            <= r["both_best"]
        )
        assert (
            0
            <= r["both_added"]
            <= r["kept_named"]
            <= r["incidence_best"] - a["incidence"]
        )
