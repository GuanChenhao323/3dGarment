from paper.plot_closure_transfer import read


def test_shared_budget_gates_and_pairing():
    data = {(r["group"], r["arm"]): r for r in read("shared_budget_scores")}
    assert len(data) == 15
    for k, v in {
        "complete": 184,
        "t2": 181,
        "t1_fail": 80,
        "signed_verified": 111,
        "signed_joint": 87,
    }.items():
        assert int(data["all", "free"][k]) == v
    for k, r in data.items():
        assert (
            0
            <= int(r["signed_joint"])
            <= int(r["signed_verified"])
            <= int(r["verified"])
            <= int(r["complete"])
            <= int(r["n"])
        )
        assert int(r["signed_joint"]) <= int(r["joint"]) <= int(r["full_rule"])
    for r in read("shared_budget_pairs"):
        a, b = [data[r["group"], k] for k in (r["a"], r["b"])]
        f = r["metric"]
        if not f.endswith("_ppm"):
            assert int(a[f]) - int(b[f]) == int(r["higher"]) - int(r["lower"])
        else:
            assert abs(int(a[f]) - int(b[f]) - int(r["diff_ppm"])) <= 1
        assert int(r["higher"]) + int(r["lower"]) <= int(a["n"])

    assert {k for g, k in data if g == "all"} == {"free", "independent", "shared"}
    assert all(
        int(v["n"])
        == {"all": 500, "unseen": 111, "novel": 42, "exact": 177, "miss": 59}[g]
        for (g, k), v in data.items()
    )
    gate = read("shared_budget_gate")
    assert len(gate) == 1 and gate[0]["arm"] == "shared"
    a = data["all", "shared"]
    for k in ("independent", "free"):
        b = data["all", k]
        if int(gate[0]["pass"]):
            assert int(a["signed_verified"]) > int(b["signed_verified"])
            assert int(a["signed_joint"]) > int(b["signed_joint"])
            assert int(a["t1_fail"]) <= int(b["t1_fail"])
            assert all(int(a[f]) >= int(b[f]) - 1001 for f in ("iou_ppm", "f1_ppm"))
