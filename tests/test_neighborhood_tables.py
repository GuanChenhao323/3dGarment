"""Public denominators, cross-table provenance and repair accounting."""

from tests.test_completed_tables import rows


def test_unchanged_correspondence():
    z = rows("neighborhood_instructions")
    assert len(z) == 72
    for v in z:
        assert v["correct"] == sum(
            v[k + "_correct"] for k in ("plain", "ease", "gather")
        )
        assert v["correct"] <= v["matched"] <= v["target"]
        assert v["full"] <= v["full_side"] <= v["complete"]
        if v["support"] == "total":
            assert (v["n"], v["target"], v["matched"], v["complete"]) == (
                500,
                14266,
                9015,
                183,
            )
    table = {(r["support"], r["partition"], r["reader"], r["labels"]): r for r in z}
    for r in rows("neighborhood_changes"):
        key = (r["support"], r["base_partition"], r["base_reader"], r["base_labels"])
        k = r["metric"]
        assert (
            r["delta"]
            == table[r["support"], "excluded", "neighbor", "program"][k] - table[key][k]
        )
        if k == "full":
            assert r["delta"] == r["gained"] - r["lost"]
    for r in rows("neighborhood_weighted"):
        if r["mode"] == "unweighted":
            v = table[r["support"], "excluded", "neighbor", r["labels"]]
            assert all(r[k] == v[k] for k in r if k != "mode")


def test_error_partition():
    z = rows("neighborhood_errors")
    assert len(z) == 12
    keys = (
        "hit",
        "tie",
        "missing",
        "no_kind",
        "no_side",
        "no_amount",
        "off_median",
        "wrong_vote",
    )
    for r in z:
        assert sum(r[k] for k in keys) == r["matched"]
        assert (
            r["full_current"]
            <= r["full_role_oracle"]
            <= r["full_candidate_oracle"]
            <= r["n"]
        )
        if r["kind"] == "all":
            for k in keys:
                assert r[k] == sum(
                    t[k]
                    for t in z
                    if t["support"] == r["support"] and t["kind"] != "all"
                )


def test_weighted_results():
    table = {
        (r["support"], r["mode"], r["labels"]): r for r in rows("neighborhood_weighted")
    }
    assert len(table) == 27
    for r in rows("neighborhood_weighted_pairs"):
        k = r["metric"]
        assert (
            r["delta"]
            == table[r["support"], r["mode"], "program"][k]
            - table[r["support"], r["base"], r["base_labels"]][k]
        )
        if k in ("full", "full_side"):
            assert r["delta"] == r["gained"] - r["lost"]
    seq = rows("neighborhood_length_diagnostic")
    assert len(seq) == 24
    for r in seq:
        assert r["correct"] == r["initial"] + r["fixed"] - r["harmed"]
        assert 0 <= r["harmed"] <= r["initial"] <= r["matched"]
        part = r["support"]
        if part == "all":
            for k in ("initial", "correct", "fixed", "harmed", "matched"):
                assert r[k] == sum(
                    t[k]
                    for t in seq
                    if t["input"] == r["input"]
                    and t["mode"] == r["mode"]
                    and t["support"] in ("seam_equal", "ease", "gather")
                )
            if r["input"] == "predicted":
                prev = table["total", r["mode"], "program"]
                assert (r["full"], r["correct"]) == (prev["full"], prev["correct"])
