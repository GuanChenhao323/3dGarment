import numpy as np
from conditional_stitch_lengths import evidence
from grade_conditional_lengths import oracle

from tests.test_plan_evidence_tables import read


def test_copattern_support_and_neutrality():
    ids = {"a": np.arange(40), "b": np.arange(8, 50), "c": np.arange(9, 50)}
    z = np.arange(42) / -4
    items = [("a", np.zeros(40)), ("b", z), ("c", z[:-1])]
    n, e = evidence(0, items, ids, {})
    assert n == 1
    assert np.all(e[:, :8] == 0)
    v = np.maximum(z[:32], -4.5)
    np.testing.assert_allclose(e[0, 8:], v - v.mean())
    np.testing.assert_allclose(np.sort(e[0]), np.sort(e[1]))
    assert not np.array_equal(e[0], e[1])
    assert np.array_equal(e, evidence(0, items, ids, {})[1])
    assert np.array_equal(
        e, evidence(0, [("a", np.arange(40)), *items[1:]], ids, {})[1]
    )
    assert evidence(0, items[:1], ids, {})[0] == 0
    assert evidence(0, items, {}, {})[0] == 0


def test_independent_choices_can_recover_a_program():
    a, b, c, d = [(p, 0) for p in "abcd"]
    keys = [(a, b), (c, d)]
    sites = {pair: (pair[0], {"source": "gt_match", "gt": pair}) for pair in keys}
    labels = {pair: ("gather", pair[0], 1.3, 100) for pair in keys}
    x = [["gather", a, b, 1.3], ["gather", c, d, 1.1]]
    y = [["gather", a, b, 1.1], ["gather", c, d, 1.3]]
    assert not oracle([x], sites, labels)
    assert not oracle([y], sites, labels)
    assert oracle([x, y], sites, labels)


def test_conditional_paired_changes():
    rows = read("conditional_lengths")
    old = {
        (r["drawing"], r["reader"], r["metric"], r["mm"]): r
        for r in read("amount_margin")
    }
    d = {
        (r["drawing"], r["reader"], r["metric"], r["mm"], r["control"]): r for r in rows
    }
    assert len(d) == len(rows) == 48
    for (arm, k, f, mm, b), r in d.items():
        assert r["n"] == 500 and r["matched"] == old[arm, k, f, mm]["matched"]
        assert r["conditional"] == d[arm, k, f, mm, "contour"]["conditional"]
        assert r["original"] + r["gained"] - r["lost"] == r["conditional"]
        assert r["difference_million"] == 2000 * (r["gained"] - r["lost"])
        if b == "contour":
            assert r["original"] == old[arm, k, f, mm]["contour"]
        if f == "full" and mm == 3 and b == "contour":
            assert r["gained"] == r["lost"] == 0


def test_conditional_opportunities():
    rows = read("conditional_lengths_support")
    w = {
        r["drawing"]: r["eligible"]
        for r in read("number_witness")
        if r["menu"] == "pool" and r["subset"] == "model"
    }
    assert len(rows) == 4
    for r in rows:
        assert (
            r["directed"]
            >= r["named"]
            >= r["eligible"]
            >= r["informative"]
            >= r["conditional_changed"]
        )
        assert r["eligible"] >= r["shuffle_changed"]
        if r["reader"] == "model":
            assert r["opportunities"] == w[r["drawing"]]
            assert (
                r["unchanged_miss"] + r["changed_miss"] + r["current"]
                == r["opportunities"]
            )
            assert r["previous"] + r["new_full"] - r["lost_full"] == r["current"]
            assert (
                max(r["previous"], r["current"])
                <= r["any_stitch"]
                < r["opportunities"] / 2
            )
