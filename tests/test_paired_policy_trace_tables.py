"""Cross-check every table partition against the frozen 8B control rows."""

from tests.test_contact_guidance_tables import index


def test_same_drawings():
    prior = index("paired8_lookup_scores", "method")
    designs = index("paired8_disagreement_designs", "support")
    seams = index("paired8_disagreement_seams", "support", "match", "axis", "bucket")
    assert len(designs) == 3 and len(seams) == 77
    root = designs["all",]
    assert root["n"] == 500 and root["complete"] == 126 and root["rejected"] == 32
    assert root["select_full"] == root["either_full"] == 71
    assert root["either_joint"] == root["emit_joint"] == 64
    for k in root:
        if k != "support":
            assert root[k] == designs["complete",][k] + designs["incomplete",][k]
    for (s, m, axis, tag), row in seams.items():
        assert row["proc"] == row["raw"] + row["proc_fix"] - row["proc_harm"]
        assert row["emit"] == row["raw"] + row["emit_fix"] - row["emit_harm"]
        assert row["emit"] - row["proc"] == row["emit_only"] - row["proc_only"]
        assert (
            row["both_correct"] + row["either_correct"]
            == row["emit_correct"] + row["proc_correct"]
        )
        assert row["either_correct"] <= row["n"]
        if s == "all":
            for k, n in row.items():
                if isinstance(n, int):
                    assert n == sum(
                        seams.get((x, m, axis, tag), {}).get(k, 0)
                        for x in ("complete", "incomplete")
                    )
    for a, p in (("emitted", "emit"), ("procedure", "proc")):
        old = prior["program_" + a,]
        for k in ("full", "verified", "joint"):
            assert root[p + "_" + k] == old["full_rule" if k == "full" else k]
        for key in ("pair", "change", "reference"):
            matched = [
                r
                for (s, m, t, _), r in seams.items()
                if (s, m, t) == ("all", "matched", key)
            ]
            assert sum(r["n"] for r in matched) == old["matched"]
            for k, v in (("fix", "repair"), ("harm", "harm"), ("correct", "correct")):
                assert sum(r[p + "_" + k] for r in matched) == old[v]


def test_permutation_bound():
    moves = index("paired8_request_order_scores", "support", "method")
    seams = index("paired8_disagreement_seams", "support", "match", "axis", "bucket")
    assert len(moves) == 12
    for tag in ("all", "complete", "incomplete"):
        a, b, c, d = [
            moves[tag, k] for k in ("original", "align", "best_move", "any_order")
        ]
        assert (
            max(a["correct"], b["correct"])
            <= c["correct"]
            <= d["correct"]
            <= d["matched"]
        )
        assert a["focus"] == sum(
            seams[tag, "matched", "pair", k + "_gather"]["emit_harm"]
            for k in ("seam_equal", "ease")
        )
        for r in (a, b, c, d):
            assert r["full"] == a["full"] and r["full_gain"] == r["full_loss"] == 0
            assert r["focus_correct"] <= r["focus_possible"] <= r["focus"]
            assert r["correct"] == sum(
                r[k] for k in ("ordinary", "ease", "gather", "other_gather")
            )
            assert r["n"] == r["complete"] + 374 * (tag != "complete")
    assert (
        moves["complete", "any_order"]["correct"]
        - moves["complete", "original"]["correct"]
        == 3
    )
    assert (
        moves["incomplete", "any_order"]["correct"]
        - moves["incomplete", "original"]["correct"]
        == 161
    )
