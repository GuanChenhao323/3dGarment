from paper.plot_closure_transfer import read


def test_lookup_denominators_and_gates():
    totals = read("neutral_lookup_scores")
    values = {(r["group"], r["arm"]): r for r in totals}
    assert len(values) == 16
    for group, n in (("all", 500), ("required", 338), ("unseen", 111), ("novel", 42)):
        rows = [r for r in totals if r["group"] == group]
        assert len({r["complete"] for r in rows}) == 1
        for r in rows:
            assert int(r["n"]) == n
            assert (
                int(r["signed_joint"])
                <= int(r["signed_verified"])
                <= int(r["verified"])
                <= int(r["complete"])
                <= n
            )
            assert int(r["signed_joint"]) <= int(r["joint"]) <= int(r["full_rule"])
    pairs = read("neutral_lookup_pairs")
    assert len(pairs) == 80
    for row in pairs:
        a, b = [values[row["group"], row[k]] for k in ("a", "b")]
        f = row["metric"]
        d = int(a[f]) - int(b[f])
        if f.endswith("_ppm"):
            assert abs(d - int(row["diff_ppm"])) <= 1
        else:
            assert d == int(row["higher"]) - int(row["lower"])
    clusters = read("neutral_lookup_clusters")
    assert len(clusters) == 4
    for r in clusters:
        assert int(r["groups"]) == 325
        key = r["metric"]
        diff = int(values["all", "late"][key]) - int(values["all", r["arm"]][key])
        assert diff * 2000 == int(r["delta_ppm"])
    for g in read("neutral_lookup_gate"):
        assert int(g["pass"]) == int(int(g["lower_ppm"]) > 0 and int(g["counts"]) == 1)
    for r in read("neutral_lookup_overlap"):
        assert int(r["shared"]) + int(r["late_only"]) == 22
        diff = int(values["all", "late"]["signed_verified"]) - int(
            values["all", r["arm"]]["signed_verified"]
        )
        assert diff == int(r["late_only"]) + int(r["late_wins_outside"]) - int(
            r["control_wins_outside"]
        )
        assert int(r["control_only"]) <= int(r["control_wins_outside"])
