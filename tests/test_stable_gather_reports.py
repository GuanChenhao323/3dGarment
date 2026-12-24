from paper.plot_closure_transfer import read


def test_same_stitch_breakdown():
    counts = read("stable_gather_counts")
    idx = {(r["group"], r["arm"], r["family"]): r for r in counts}
    assert len(idx) == 48
    for (_, _, family), r in idx.items():
        assert family in ("seam_equal", "ease", "minimum", "other")
        assert int(r["targets"]) == sum(
            int(r[f])
            for f in (
                "missing",
                "flip",
                "solve",
                "remap",
                "length",
                "role",
                "amount",
                "own",
                "passed",
            )
        )
        assert int(r["passed"]) == int(r["strict"]) <= int(r["stable"])
        assert (
            int(r["strict"])
            <= int(r["both"])
            <= int(r["instruction"])
            <= int(r["targets"])
        )
    for start in read("neutral_lookup_scores"):
        if start["group"] == "required":
            continue
        g, k = start["group"], start["arm"]
        assert idx[g, k, "other"]["instruction"] == start["nonmodal_hits"]
        rows = [r for r in counts if (r["group"], r["arm"]) == (g, k)]
        assert sum(int(r["targets"]) - int(r["missing"]) for r in rows) == int(
            start["matched"]
        )
        if g == "all":
            assert sum(int(r["targets"]) for r in rows) == 14266
            assert int(idx[g, k, "other"]["targets"]) == 2463
    changes = read("stable_gather_pairs")
    assert len(changes) == 144
    for r in changes:
        a, b = [idx[r["group"], k, r["family"]] for k in ("late", r["control"])]
        f = r["metric"]
        assert int(a[f]) - int(b[f]) == int(r["gain"]) - int(r["loss"])
        assert int(r["more"]) <= int(r["gain"]) and int(r["fewer"]) <= int(r["loss"])
        assert a["missing"] == b["missing"] and a["flip"] == b["flip"]


def test_paired_design_intervals():
    changes = {
        (r["control"], r["family"], r["metric"]): r
        for r in read("stable_gather_pairs")
        if r["group"] == "all"
    }
    intervals = {
        (r["control"], r["family"], r["metric"]): r
        for r in read("stable_gather_clusters")
    }
    assert len(changes) == len(intervals) == 48
    for k, r in intervals.items():
        assert int(r["groups"]) == 325
        q = changes[k]
        assert int(r["delta_ppm"]) == 2000 * (int(q["gain"]) - int(q["loss"]))
    for r in read("stable_gather_gate"):
        key = r["control"], "other", "strict"
        assert intervals[key]["lo_ppm"] == r["lo_ppm"]
        assert int(r["gain"]) <= int(changes[key]["more"])
        assert int(r["loss"]) <= int(changes[key]["fewer"])
        assert int(r["pass"]) == int(
            int(r["lo_ppm"]) > 0 and int(r["gain"]) > int(r["loss"])
        )


def test_empty_family_replay():
    import pytest

    from experiments.structure.verify_stable_gather import restore_counts

    d = {k: {} for k in ("seam_equal", "ease", "minimum", "other")}
    restore_counts(d)
    assert d["other"]["instruction"] == 0
    d["other"] = {"targets": 4}
    with pytest.raises(ValueError):
        restore_counts(d)
