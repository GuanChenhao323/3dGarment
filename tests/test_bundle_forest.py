import itertools

import numpy as np
import pytest
from predict_bundle_forest import forest, link, maximize
from predict_forest_amount import nearest, select

from tests.test_plan_evidence_tables import read


def test_support_correction_and_unknown_margin():
    assert link(np.array([[15, 0], [0, 16]])) is None
    assert link(np.array([[8, 8], [8, 8]])) is None
    assert link(np.array([[0, 32], [0, 0]])) is None
    weight, lift = link(np.array([[16, 0, 0], [0, 16, 0]]))
    assert weight > 0 and lift[0, 0] > 0 > lift[0, 1]
    np.testing.assert_allclose(lift[:, 2], 0)


def test_cycle_break_and_exact_ragged_maximum():
    rng = np.random.default_rng(37)
    widths = [2, 3, 3, 4, 2, 4]
    u = {k: rng.normal(size=w) for k, w in enumerate(widths)}
    links = {
        (a, b): (float(a + b), rng.normal(size=(widths[a], widths[b])))
        for a, b in itertools.combinations(u, 2)
    }
    tree = forest(u, links)
    assert set(tree) == {(i, 5) for i in range(5)}
    chosen = maximize(u, tree)

    def score(p):
        return sum(u[i][p[i]] for i in u) + sum(
            w[p[a], p[b]] for (a, b), w in tree.items()
        )

    assert score(chosen) == pytest.approx(
        max(map(score, itertools.product(*map(range, widths))))
    )
    with pytest.raises(ValueError, match="tree"):
        maximize(u, {**tree, (1, 2): links[1, 2][1]})


def test_joint_training_rows_reverse_independent_majorities():
    ids = np.arange(40)
    shared = (ids < 10) | (ids >= 31)
    a = np.stack((ids < 21, shared), axis=1)
    b = np.stack((ids >= 19, shared), axis=1)
    cells = {0: (ids, a), 1: (ids, b)}
    assert select(cells, [(0, 1)], product=True) == ({0: 0, 1: 0}, 1)
    assert select(cells, [(0, 1)]) == ({0: 1, 1: 1}, 1)
    cells[1] = ids + 9, b
    assert select(cells, [(0, 1)]) == ({0: 0, 1: 0}, 0)
    np.testing.assert_array_equal(nearest(np.ones(40), ids), ids[:32])


def test_aggregate_checks():
    for prefix, methods in (("forestgrade", 4), ("forestnum", 6)):
        counts = read(prefix + "_scores")
        assert len(counts) == 3 * 3 * methods
        for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
            for s in (1212, 1214, 1215):

                def pick(table, tag=tag, s=s):
                    return [v for v in table if v["support"] == tag and v["seed"] == s]

                z = {r["method"]: r for r in pick(counts)}
                assert len(z) == methods
                (b,) = pick(read(prefix + "_bounds"))
                assert b["n"] == n
                for r in z.values():
                    assert (
                        0
                        <= r["named"]
                        <= r["possible"]
                        <= r.get("grid", b.get("grid"))
                        <= r.get("side", n)
                        <= n
                    )
                for r in pick(read(prefix + "_pairs")):
                    k = r["metric"]
                    assert (
                        z[r["method"]][k] - z[r["control"]][k] == r["gain"] - r["loss"]
                    )
                if prefix == "forestnum":
                    other = {r["method"]: r for r in pick(read("forestgrade_scores"))}
                    for k in ("possible", "named", "matched"):
                        assert z["median"][k] == other["forest"][k]
                    assert b["grid"] == other["forest"]["grid"]
