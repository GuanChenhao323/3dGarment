from collections import defaultdict
from itertools import product

import numpy as np
from predict_gather_vectors import boxes, decide, normalize, optimize


def test_exhaustive():
    rng = np.random.default_rng(18)
    for d in (1, 2, 3, 4):
        for _ in range(12):
            w = normalize(rng.normal(size=(6, 3)))
            t = rng.integers(11, 22, (6, d)) / 10
            a, b = boxes(t, rng.choice([0, 60, 180], size=d))
            m, v, base, score = optimize(a, b, w)

            def mass(point, a=a, b=b, w=w):
                return w[((a <= point) & (b >= point)).all(1)].sum(0)

            grid = list(product(*(np.unique(x) for x in a.T)))
            vals = np.array([mass(point) for point in grid])
            np.testing.assert_allclose(score, vals.max(0), atol=1e-12)
            for j in range(3):
                expect = (
                    m[j]
                    if score[j] <= base[j] + 1e-12
                    else grid[int(np.argmax(vals[:, j] >= score[j] - 1e-12))]
                )
                np.testing.assert_array_equal(v[j], expect)
                np.testing.assert_allclose(mass(v[j])[j], score[j], atol=1e-12)
            if d == 1:
                np.testing.assert_array_equal(m, v)


def test_disjoint_marginals_and_tie():
    a = np.array([[1.2, 2], [2, 1.2]])
    m, v, s, t = optimize(a, a, np.full((2, 1), 0.5))
    assert m.tolist() == [[1.2, 1.2]] and v.tolist() == [[1.2, 2]]
    assert s[0] == 0 and t[0] == 0.5


def test_closed_intervals():
    a = np.array([[1.1], [1.2]])
    b = np.array([[1.2], [2.0]])
    m, v, s, t = optimize(a, b, np.full((2, 1), 0.5))
    assert s[0] == t[0] == 1 and m[0, 0] == v[0, 0] == 1.2


def test_unsupported():
    groups = [{"key": ["x", "y"], "slots": [1, 2], "raw": [1.2, 1.6]}]
    p = decide(
        groups, {1: {"values": {"shared": 1.4}}}, defaultdict(dict), None, None, 1
    )
    assert p["common"] == 0 and set(groups[0]["values"].values()) == {1.4}


def test_ranks_and_chance():
    from audit_gather_retrieval import chance, ranks

    scores = np.array([[2.0, 1.0, 1.0], [2.0, 0.0, 2.0], [2.0, 2.0, 3.0]])
    assert ranks(scores, np.array([False, True, True])).tolist() == [2, 1, 1]
    assert ranks(scores, np.zeros(3, dtype=bool)).tolist() == [4, 4, 4]
    assert np.isclose(chance(10, 2, 2), 1 - 8 * 7 / 90)
    assert chance(10, 10, 10) == 1 and chance(10, 0, 10) == 0


def test_single_witness_per_garment():
    from grade_gather_vectors import correct, sufficient

    groups = [{"key": [a, b], "slots": [j]} for j, (a, b) in enumerate(("ab", "cd"))]
    ops = [["gather", [a, 0], [b, 0], 1.2] for a, b in ("ab", "cd")]
    req = [[[{"t": t, "y": 100}] for t in vs] for vs in ((1.2, 2.0), (2.0, 1.2))]
    assert correct(ops, groups, req) == 1
    t = {tuple(g["key"]): {0: (1.2, 1, 1), 1: (2.0, 1, 1)} for g in groups}
    assert sufficient(groups, req, t) == {"individual": 1, "tuples": 0}


def test_report_controls_and_figure():
    from plot_gather_vectors import ROOT, figure, read

    assert figure() == (ROOT / "paper/gather_vectors.svg").read_text(encoding="utf8")
    counts = {(r["subset"], r["method"]): r for r in read("vecpool_totals")}
    for row in read("vecpool_pairs"):
        a, b = [
            int(counts[row["subset"], m][row["metric"]])
            for m in ("joint", row["control"])
        ]
        assert a - b == int(row["delta"])
        if row["metric"] != "correct":
            assert a - b == int(row["gain"]) - int(row["loss"])
    s = read("groupedit_support")[0]
    assert (
        int(s["single"]) + int(s["multi"]) + int(s["both"])
        == int(s["one"]) + int(s["several"])
        == 45
    )
    assert [r["method"] for r in read("vecrank_pairs") if int(r["advance"])] == [
        "reference_worst"
    ]
    assert read("vecpool_gate")[0]["advance"] == "0"
