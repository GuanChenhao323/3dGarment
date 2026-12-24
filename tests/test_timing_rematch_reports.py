from paper.plot_closure_transfer import read


def test_rematched_stages_and_pairs():
    data = {(r["group"], r["arm"]): r for r in read("timing_rematch")}
    control = {(r["group"], r["arm"]): r for r in read("closure_timing")}
    assert len(data) == 20
    for k, r in data.items():
        assert (
            int(r["signed_joint"])
            <= int(r["signed_verified"])
            <= int(r["verified"])
            <= int(r["complete"])
            <= int(r["n"])
        )
        assert int(r["signed_joint"]) + sum(
            int(v) for m, v in r.items() if m.startswith("first_")
        ) == int(r["n"])
        if k in control:
            assert r["ready"] == control[k]["solved_ready"]
            assert r["t1_fail"] == control[k]["solved_cut"]
            if k[1] != "baseline":
                assert r["self_pass"] == control[k]["solved_length"]
    assert (
        data["gain", "late"]["ready"] == "0" and data["gain", "full"]["ready"] == "57"
    )
    assert (
        data["eligible", "baseline"]["complete"]
        == data["eligible", "late"]["complete"]
        == "118"
    )
    pairs = read("timing_rematch_pairs")
    assert len(pairs) == 24
    for r in pairs:
        a, b = [data[r["group"], r[side]] for side in ("a", "b")]
        for m in r:
            if m.endswith("_gain"):
                f = m[:-5]
                assert int(a[f]) - int(b[f]) == int(r[m]) - int(r[f + "_loss"])
