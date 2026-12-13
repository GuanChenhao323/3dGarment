from draw_completed_pairs import policies, project


def test_side_and_fixed():
    codes = [0, ["ease", 0, 0.1], ["gather", 1, 1.5]]
    r = policies(codes)
    assert r["program"] == [0, 0, ["gather", 1, 1.5]]
    assert r["program_fixed"] == [0, 0, ["gather", 1, 1.1]]
    assert r["equal"] == [0] * 3
    assert codes[1][0] == "ease"
    assert all(
        v["status"] == "generation_rejected"
        for v in project({"status": "limit"}, r).values()
    )
