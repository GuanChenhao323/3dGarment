from tests.test_degree_forest_tables import records


def test_continuous_superset_and_paired_controls():
    rows = records("program_interpolation_scores")
    assert len(rows) == 3
    for r, p in zip(rows, records("program_peer_support"), strict=True):
        assert all(r[k] == p[k] for k in ("group", "n", "whole", "bundle", "scalar"))
        assert (
            r["whole"] <= r["whole_mix"] <= r["bundle_mix"] == r["scalar_mix"] <= r["n"]
        )
        assert r["bundle"] <= r["bundle_mix"]
        assert 0 <= r["gather_outside"] <= r["gather"]
        assert 0 <= r["ease_outside"] <= r["ease"]
        assert r["n"] - r["scalar_mix"] <= r["gather_outside"] + r["ease_outside"]
    r = rows[-1]
    assert (r["whole"], r["whole_mix"], r["scalar_mix"]) == (795, 1376, 1524)
    assert r["scalar_mix"] * 2 > r["n"]
    assert (r["whole_mix"] - r["whole"]) * 2 < r["n"] - r["whole"]
