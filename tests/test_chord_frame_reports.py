from paper.plot_closure_transfer import read


def test_chord_gates_and_pairing():
    data = {(r["group"], r["arm"]): r for r in read("chord_frame_scores")}
    assert len(data) == 20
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
    for r in read("chord_frame_pairs"):
        a, b = [data[r["group"], k] for k in (r["arm"], "free")]
        f = r["metric"]
        if not f.endswith("_ppm"):
            assert int(a[f]) - int(b[f]) == int(r["higher"]) - int(r["lower"])
        else:
            assert abs(int(a[f]) - int(b[f]) - int(r["diff_ppm"])) <= 1
        assert int(r["higher"]) + int(r["lower"]) <= int(a["n"])
    for r in read("chord_frame_gate"):
        assert (r["arm"] == "frame") == bool(int(r["primary"]))
        if int(r["pass"]):
            z = data["all", r["arm"]]
            assert int(z["signed_verified"]) > 111 and int(z["signed_joint"]) > 87
            assert int(z["t1_fail"]) <= 80
