from paper.plot_closure_transfer import read


def test_motion_and_status():
    scores = {(r["group"], r["arm"]): r for r in read("timing_motion")}
    source = {(r["group"], r["arm"]): r for r in read("closure_timing")}
    assert len(scores) == 15
    for key, r in scores.items():
        assert r["n"] == source[key]["n"] and r["ready"] == source[key]["solved_ready"]
        assert int(r["local_over"]) == 0
        assert int(r["valid"]) + int(r["failed"]) + int(r["invalid"]) == int(r["n"])
        if key[1] in ("baseline", "late"):
            assert r["center_micro"] == "0" and r["total_over"] == "0"
    for t in read("timing_motion_pairs"):
        a, b = [scores[t["group"], t[k]] for k in ("a", "b")]
        assert int(t["gains"]) - int(t["losses"]) == int(a["ready"]) - int(b["ready"])
        assert sum(
            int(t[k])
            for k in ("invalid", "endpoint", "direction", "coupled", "feasible")
        ) == int(t["gains"])
        if t["common"] == a["n"]:
            for k in ("iou_micro", "chamfer_micro"):
                assert abs(int(t[k]) - int(a[k]) + int(b[k])) <= 1
