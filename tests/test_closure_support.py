from tests.test_completed_tables import rows, table


def test_generated_novelty_denominators():
    data = rows("structural_support")
    totals = table("structural_closure", 42)
    assert len(data) == 84
    for k in ("exact", "runs"):
        for m in {x["method"] for x in data}:
            a = [x for x in data if x["scope"] == k and x["method"] == m]
            assert len(a) == len({x["subset"] for x in a}) == 6
            assert sum(r["designs"] for r in a) == 500
            base = totals["total", m, ""]
            for f in (
                "verified",
                "complete",
                "t2",
                "nonmodal",
                "pinned",
                "pinned_over",
                "nonmodal_hit",
            ):
                assert sum(r[f] for r in a) == base[f]
            for f in ("iou_ppm", "f1_ppm"):
                assert abs(sum(r[f] for r in a) / 500 - base[f]) <= 0.501
            assert (
                sum(x["designs"] for x in a if x["subset"].endswith("reject"))
                == base["generation_rejected"]
            )
            if k == "exact":
                assert sum(x["recovered_verified"] for x in a) == base["exact_verified"]
                unseen = [x for x in a if x["subset"].startswith("new_")]
                assert sum(r["designs"] for r in unseen) == 111
                for f in ("verified", "pinned", "nonmodal_hit"):
                    assert sum(r[f] for r in unseen) == totals["unseen", m, ""][f]
            for r in a:
                goal, out = r["subset"].split("_")
                assert r["recovered_verified"] <= min(r["verified"], r["recovered"])
                if goal != out:
                    assert r["recovered"] == 0
                assert r["recovered_structures"] <= min(
                    r["recovered"], r["output_structures"], r["target_structures"]
                )
                assert r["fewer"] + r["more"] <= r["designs"]
