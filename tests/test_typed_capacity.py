import pytest
from typed_capacity import CHOICES, solve

from tests.test_plan_evidence_tables import read


def test_within_pair_correlation_and_unique_assignment():
    a, b = ("A", 0), ("B", 0)
    c, d = ("A", 1), ("B", 1)
    keys = [(a, b), (c, d)]

    def entry(u, v):
        flat = ["seam_equal", u, v]
        gathered = ["gather", u, v, 1.4]
        return [flat], [gathered], [flat, gathered]

    choices = {k: entry(*k) for k in keys}
    # Complete training vectors have either two equalities or two gathers.
    truth = {(a, b): ("seam_equal", a, None, 100), (c, d): ("gather", c, 1.4, 100)}
    z = solve(choices, truth)
    assert z["operations"] == z["mode"] == z["bundle"] == [1, 1, 1]
    assert z["independent"] == [0, 0, 0]
    truth[c, d] = ("gather", c, 1.8, 100)
    assert solve(choices, truth)["independent"] == [0, 0, 1]
    with pytest.raises(ValueError):
        solve({**choices, (("A", 0), ("B", 2)): entry(a, b)}, truth)


def test_slot_permutation_and_multiple_identical_leaves():
    variants = {}
    truth = {}
    for i in range(4):
        a, b = ("C", i), (str(i), 0)
        role = ["ease", b, a, 0.01 * (i + 1)]
        variants[a, b] = ([role], [role], [role])
        truth[a, b] = ("ease", b, 0.01 * (4 - i), 500)
    assert solve(variants, truth) == {key: [0, 0, 0] for key in CHOICES}


def test_public_tables():
    old = {
        (x["support"], x["seed"], x["method"]): x for x in read("typed_repeat_scores")
    }
    ix = {(x["support"], x["seed"], x["model"]): x for x in read("typedbound_counts")}
    assert len(ix) == 27
    for key, v in ix.items():
        base = old[key]
        assert (
            v["n"] == base["n"] == v["invalid"] + v["count"] + v["graph"] + v["mapped"]
        )
        assert base["incidence"] == v["incidence"] <= v["mapped"]
        for i in CHOICES:
            assert v[i + "_three"] <= v[i + "_side"] <= v[i + "_kind"] <= v["mapped"]
        for k in ("kind", "side", "three"):
            assert (
                max(v["operations_" + k], v["mode_" + k])
                <= v["bundle_" + k]
                <= v["independent_" + k]
            )
        for i in ("operations", "mode"):
            assert base[i + "_full_rule"] == v[i + "_named"] <= v[i + "_three"]
    pairs = read("typedbound_pairs")
    assert len(pairs) == 45
    for r in pairs:
        s, j, m, k = (r[t] for t in ("support", "seed", "control", "reader"))
        assert (
            ix[s, j, "typed"]["operations_three"] - ix[s, j, m][k + "_three"]
            == r["gain"] - r["loss"]
        )
        if k in ("bundle", "independent"):
            assert r["gain"] == 0
    for r in read("typedbound_mean"):
        seq = [
            p
            for p in pairs
            if all(p[k] == r[k] for k in ("support", "control", "reader"))
        ]
        assert len(seq) == 3
        assert (
            abs(
                sum(p["gain"] - p["loss"] for p in seq) * 1e6 / (3 * r["n"])
                - r["delta_ppm"]
            )
            <= 0.501
        )
