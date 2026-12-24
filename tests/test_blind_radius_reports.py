from paper.plot_closure_transfer import read


def test_blind_radius_cohorts_and_comparison():
    data = {(r["group"], r["arm"]): r for r in read("blind_radius_scores")}
    motion = {r["arm"]: r for r in read("blind_radius_motion")}
    assert len(data) == 15
    for (group, k), r in data.items():
        assert int(r["n"]) == {"all": 500, "unseen": 111, "novel": 42}[group]
        assert int(r["valid"]) + int(r["solver_failed"]) + int(
            r["relation_rejected"]
        ) == int(r["n"])
        assert (
            int(r["signed_joint"])
            <= int(r["signed_verified"])
            <= int(r["verified"])
            <= int(r["complete"])
        )
        assert int(r["signed_joint"]) <= int(r["joint"]) <= int(r["full_rule"])
        if group == "all":
            assert motion[k]["valid"] == r["valid"]
    for k, expected in {
        "early": (115, 181),
        "late": (87, 123),
        "equal10": (66, 101),
    }.items():
        assert tuple(int(data["all", k][m]) for m in ("verified", "t2")) == expected
    assert data["all", "early"]["signed_joint"] == "87"
    assert data["all", "early"]["signed_verified"] == "111"
    pairs = read("blind_radius_pairs")
    assert len(pairs) == 180
    for r in pairs:
        a, b = [data[r["group"], r[k]] for k in ("a", "b")]
        metric = r["metric"]
        if metric.endswith("_ppm"):
            assert abs(int(a[metric]) - int(b[metric]) - int(r["diff_ppm"])) <= 1
        else:
            assert int(a[metric]) - int(b[metric]) == int(r["higher"]) - int(r["lower"])
    (gate,) = read("blind_radius_gate")
    assert int(gate["pass"]) == int(
        int(gate["counts_and_fidelity"]) and int(gate["lower_ppm"]) > 0
    )
