"""Verify the crossed 3-by-3 support, diagonal, outcomes and contrasts."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_ring_cross_support_and_contrasts():
    previous = cells("ring_credit")
    data = cells("ring_cross")
    assert len(data) == 27
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        base = data[tag, "old_old"]
        observed = [r for (t, _), r in data.items() if tag == t]
        upper = next(r for r in read("ring_cross_union") if r["subset"] == tag)
        assert len(observed) == 9 and int(upper["n"]) == n
        for k in (
            "support",
            "first_graph",
            "first_exact",
            "first_direction",
            "first_amount",
        ):
            assert max(int(r[k]) for r in observed) <= int(upper[k]) <= n
        for row in observed:
            bank, score = row["method"].split("_")
            before = previous[tag, bank]
            assert int(row["n"]) == n and row["support"] == before["support"]
            if bank == score:
                assert all(row[k] == v for k, v in before.items() if k != "method")
            assert int(row["first_exact"]) - int(base["first_exact"]) == (
                int(row["gain_new"])
                + int(row["gain_kept"])
                - int(row["loss_removed"])
                - int(row["loss_kept"])
            )
            if bank == "old":
                assert (
                    row["bank_changed"] == row["gain_new"] == row["loss_removed"] == "0"
                )
            if score == "old":
                assert row["score_changed"] == "0"
        pairs = read("ring_cross_pairs_" + tag)
        assert (
            len(pairs)
            == len({(p["method"], p["control"], p["metric"]) for p in pairs})
            == 324
        )
        for p in pairs:
            a, b = [data[tag, p[k]] for k in ("method", "control")]
            k = p["metric"]
            assert int(p["gain"]) - int(p["loss"]) == int(a[k]) - int(b[k])
            if p["control"] == "old_old" and k == "first_exact":
                assert int(p["gain"]) == int(a["gain_new"]) + int(a["gain_kept"])
                assert int(p["loss"]) == int(a["loss_removed"]) + int(a["loss_kept"])
