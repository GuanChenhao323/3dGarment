from itertools import permutations

import numpy as np
import pytest
from assignment_envelope import TOL, assignments


def test_against_every_injection():
    rng = np.random.default_rng(5959)
    for m, n in [(1, 4), (2, 3), (3, 3), (3, 5), (4, 4)]:
        for _ in range(20):
            c = rng.integers(3, size=(m, n)) + rng.uniform(0, TOL, size=(m, n))
            scores = {
                tuple(enumerate(p)): sum(c[i, j] for i, j in enumerate(p))
                for p in permutations(range(n), m)
            }
            want = {k for k, x in scores.items() if x <= min(scores.values()) + TOL}
            assert set(assignments(c)) == want
            assert {
                tuple(sorted((j, i) for i, j in p)) for p in assignments(c.T)
            } == want


def test_excess_ties_stop():
    with pytest.raises(OverflowError):
        list(assignments(np.zeros((3, 3)), limit=5))
    with pytest.raises(ValueError):
        list(assignments([[np.nan]]))
    assert len(list(assignments([[0.0, TOL / 2]]))) == 2
    assert len(list(assignments([[0.0, TOL * 2]]))) == 1


def test_external_coverage_and_bounds():
    from tests.test_completed_tables import rows, table

    results = table("external_assignment_bounds", 16)
    source = {v["support"]: v for v in rows("external_original_capacity")}
    blind = table("external_original_scores", 48)
    codec = {v["support"]: v for v in rows("external_8b_capacity")}
    assert set(codec) == set(source) and len(codec) == 8
    for family, r in codec.items():
        n = r["n"]
        assert (
            n
            == r["program"]
            == r["geometry"]
            == r["address"]
            == r["self_complete"]
            == r["fixed_complete"]
        )
        assert 0 < max(r["program_max"], r["geometry_max"]) < 8192
        assert source[family]["gt_links"] == r["stitches"] == r["fixed_matched"]
        assert n == r["tied_loss"] + r["strict_loss"] + r["edge_loss"] + r["complete"]
        for arm in ("codec", "separate"):
            v = results[family, arm, ""]
            assert 0 <= v["low_ppm"] <= v["high_ppm"] <= 1000000
            baseline = r if arm == "codec" else blind[family, arm, ""]
            assert v["n"] == n and v["matched"] == baseline["matched"]
            assert v["complete"] == baseline["complete"]
            assert 0 <= v["changes"] <= v["tied"] <= n
            assert (
                v["low_complete"]
                <= v["complete"]
                <= v["high_complete"]
                <= v["same_count"]
                <= n
            )
            assert v["low"] <= v["matched"] <= v["high"] <= r["stitches"]
            assert v["high_complete"] == (n if arm == "codec" else 0)
            if family == "all":
                for k in (
                    "n",
                    "tied",
                    "changes",
                    "low",
                    "matched",
                    "high",
                    "low_complete",
                    "complete",
                    "high_complete",
                    "same_count",
                ):
                    assert v[k] == sum(
                        results[s, arm, ""][k] for s in codec if s != "all"
                    )
    assert results["all", "separate", ""]["high"] == 27
    assert results["jacket_sleeveless", "separate", ""]["tied"] == 0
