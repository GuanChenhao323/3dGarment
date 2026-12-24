from paper.plot_closure_transfer import read


def test_wider_late_projection():
    data = {(r["group"], r["arm"]): r for r in read("timing_radius")}
    control = {(r["group"], r["arm"]): r for r in read("closure_timing")}
    motion = {(r["group"], r["arm"]): r for r in read("timing_motion")}
    assert len(data) == 9
    for k, row in data.items():
        assert (
            0
            <= int(row["ready"])
            <= int(row["length"])
            <= int(row["n"]) - int(row["failed"])
        )
        if k in control:
            for m in ("length", "ready", "over", "cut"):
                assert row[m] == control[k]["solved_" + m]
            for m in ("total_micro", "iou_micro", "chamfer_micro"):
                assert row[m] == motion[k][m]
    pairs = read("timing_radius_pairs")
    assert len(pairs) == 6
    for r in pairs:
        a, b = [data[r["group"], r[arm]] for arm in ("a", "b")]
        for m in ("ready", "length"):
            assert int(a[m]) - int(b[m]) == int(r[m + "_gain"]) - int(r[m + "_loss"])
        if a["failed"] == "0":
            assert int(b["over"]) - int(a["over"]) == int(r["fixed"]) - int(r["broken"])
    (causes,) = read("timing_radius_causes")
    assert sum(map(int, causes.values())) == 57
    assert causes["recovered"] == data["gain", "wide"]["ready"]
    assert (
        data["gain", "full"]["ready"] == "57" and data["gain", "late"]["ready"] == "0"
    )


def test_timing_figure():
    from paper.plot_timing_radius import OUT, render

    assert OUT.read_text(encoding="utf8") == render()
