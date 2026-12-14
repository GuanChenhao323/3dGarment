"""Reconcile the paired development study from aggregate data only."""

from tests.test_completed_tables import rows


def grid(name):
    raw = rows(name)
    index = {(r["support"], r["method"]): r for r in raw}
    assert len(index) == len(raw)
    return index


S = grid("garment_modes_scores")
G = grid("garment_modes_gates")


def test_modes():
    assert len(S) == 56 and len(G) == 16
    old = grid("role_amount_scores")
    for (tag, m), r in S.items():
        assert (
            r["valid"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            + r["solver_failed"]
            == r["n"]
        )
        assert r["exact_verified"] <= r["verified"] <= r["strict"] <= r["t2"]
        if m in ("equal", "learned", "table") and (tag, m) in old:
            for k in r:
                if k in old[tag, m]:
                    assert r[k] == old[tag, m][k]
        if tag == "all":
            assert r["n"] == 388 and r["generation_rejected"] >= 17
            for k in (
                "n",
                "valid",
                "t2",
                "verified",
                "matched",
                "over",
                "exact_verified",
                "t1_fail",
            ):
                for part in (("seen", "unseen"), ("none", "modal", "other")):
                    assert sum(S[g, m][k] for g in part) == r[k]
    for (tag, _), r in G.items():
        assert sum(r[f"chosen_{i}"] for i in range(4)) == r["plans"] <= r["n"]
        assert r["plans"] + r["multi"] <= r["distinct"] <= r["plans"] + 3 * r["multi"]
        assert 250000 <= r["confidence_ppm"] <= 1000000
        if tag == "all":
            assert r["plans"] == 371


def test_moves():
    for r in rows("garment_modes_moves"):
        a, b = [S[r["support"], r[k]] for k in ("method", "control")]
        assert a["matched"] == r["same"] + r["added"]
        assert b["matched"] == r["same"] + r["removed"]
        assert a["over"] == r["added_bad"] + r["introduced"] + r["bad_both"]
        assert b["over"] == r["removed_bad"] + r["repaired"] + r["bad_both"]
    for r in rows("garment_modes_paired"):
        a, b = [S[r["support"], r[k]] for k in ("method", "control")]
        assert r["n"] == r["higher"] + r["lower"] + r["tied"]
        k = r["metric"]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - r["ppm"]) <= 1
        else:
            assert a[k] - b[k] == r["higher"] - r["lower"]
            assert r["ppm"] == round((a[k] - b[k]) * 1e6 / r["n"])


def test_invariant():
    fixed = {r["method"]: r for r in rows("garment_modes_invariant")}
    assert len(fixed) == 17 and fixed["learned"]["bad"] == 237
    for m in ("equal", "table", "learned"):
        assert fixed[m]["clean"] == 0
    for r in fixed.values():
        assert 0 <= r["clean"] <= r["directed"] <= r["n"] == 36
    for name, chosen in (("shared", "shared"), ("independent", "independent_mode")):
        best = fixed["best_" + name]
        for m in (chosen, *(name + "_" + str(i) for i in range(4))):
            assert best["bad"] <= fixed[m]["bad"]
            for k in ("clean", "directed"):
                assert best[k] >= fixed[m][k]


def test_pinned_programs():
    fixed = grid("garment_modes_fixed")
    ceiling = grid("garment_modes_capacity")
    assert len(fixed) == 35 and len(ceiling) == 10
    for (k, m), r in fixed.items():
        assert r["hits"] <= r["roles"] <= r["matched"]
        assert (
            r["post"] - fixed[k, "learned"]["post"] == r["repaired"] - r["introduced"]
        )
        if k == "all":
            assert r["matched"] == 6207
            for t in ("matched", "roles", "hits", "post", "repaired", "introduced"):
                assert r[t] == sum(
                    fixed[part, m][t]
                    for part in ("other_gather", "seam_equal", "modal", "ease")
                )
    for (k, m), r in ceiling.items():
        primary = m if m == "shared" else "independent_mode"
        assert fixed[k, primary]["hits"] <= r["whole"] <= r["per_seam"] <= r["matched"]
        assert (
            fixed[k, primary]["all_hits"]
            <= r["whole_all"]
            <= r["per_seam_all"]
            <= r["designs"]
        )
    assert fixed["other_gather", "learned"]["hits"] == 86
    assert fixed["all", "learned"]["post"] == 6207 - 679


def test_chosen_programs():
    v = grid("garment_modes_results")
    fixed = grid("garment_modes_fixed")
    assert len(v) == 40
    for (tag, m), r in v.items():
        assert r["other_post"] <= r["other"] <= r["matched_fixed"]
        assert r["post"] <= r["matched_fixed"]
        if tag == "all":
            assert r["other"] == 648 and r["matched_fixed"] == 6207
            if m in ("learned", "shared"):
                assert r["post"] == fixed["all", m]["post"]
                assert r["other_post"] == fixed["other_gather", m]["post"]
        if m in ("learned", "shared"):
            assert all(r[k] == val for k, val in S[tag, m].items())
    for c in rows("garment_modes_contrasts"):
        a, b = [v[c["support"], c[t]] for t in ("method", "control")]
        k = c["metric"]
        assert c["n"] == c["higher"] + c["lower"] + c["tied"]
        if not k.endswith("_ppm"):
            assert c["ppm"] == round((a[k] - b[k]) * 1e6 / c["n"])


def test_conditional_comparisons():
    scores = {**S, **grid("garment_modes_results")}
    rows_by_pair = rows("garment_modes_partition")
    for m, b in {(v["method"], v["control"]) for v in rows_by_pair}:
        seq = [r for r in rows_by_pair if (r["method"], r["control"]) == (m, b)]
        assert sum(r["n"] for r in seq) == 388
        for k in ("t2", "verified"):
            for arm, col in ((m, "method"), (b, "control")):
                assert sum(r[k + "_" + col] for r in seq) == scores["all", arm][k]
        for r in seq:
            assert r["gain"] - r["loss"] == r["t2_method"] - r["t2_control"]
    data = rows("garment_modes_ceiling")
    assert len(data) == 12
    for r in data:
        assert r["n"] == 36 and r["seams"] == (988 if r["support"] == "all" else 257)
        assert r["whole"] <= r["local"] <= r["seams"]
        assert r["whole_complete"] <= r["local_complete"] <= 36
        if r["metric"] == "length" and r["support"] == "all":
            ref = grid("garment_modes_invariant")["invariant", "best_" + r["method"]]
            assert r["whole"] + ref["bad"] == r["seams"]
            assert r["whole_complete"] == ref["directed"]


def test_figure():
    from scripts.plot_garment_modes import ROOT, figure

    assert (ROOT / "paper/garment_modes.svg").read_text("utf8") == figure()
