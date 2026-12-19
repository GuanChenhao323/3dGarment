from orbit_radius import tables


def test_design_and_seam_denominators():
    def row(k):
        return {"within": int(k is not None and k <= 10), "radius": k, "cut_ok": 1}

    def case(r, indices):
        return {
            "remaining": bool(indices),
            "single": [{"type": "gather", **row(k)} for k in indices],
            "bounds": {"emitted": row(0), "declared": row(r), "union": row(None)},
        }

    output = tables(
        [case(5, []), case(21, [5, 11, 20]), case(None, [None]), case(12, [9, 10])]
    )
    counts = output["oradius_counts.csv"][4]
    assert (
        counts["n"],
        counts["above_ten"],
        counts["above_twenty"],
        counts["infeasible"],
    ) == (3, 2, 1, 1)
    t = output["oradius_single.csv"][0]
    assert (t["n"], t["blocked"], t["seams"], t["seams_blocked"]) == (3, 2, 6, 3)
