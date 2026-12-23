from tests.test_boundary_beam_reports import read


def test_unprotected_and_cross_counts():
    s = {r["mode"]: r for r in read("resize_guard")}
    assert len(s) == 9
    raw = {
        v["mode"]: v
        for v in read("resize_parents")
        if v["parent"] == "raw" and v["subset"] == "verified"
    }
    for k in ("hold", "equal", "emitted", "lookup"):
        for col in ("ok", "mean_um", "ok_ppm", "cut", "own_fail"):
            assert s[k][col] == raw[k][col]
    contrasts = read("resize_guard_pairs")
    assert len(contrasts) == 24
    for r in contrasts:
        a, b = s[r["method"]], s[r["control"]]
        gain, loss = int(r["gain"]), int(r["loss"])
        assert gain + int(r["common"]) == int(a["ok"]) and loss + int(
            r["common"]
        ) == int(b["ok"])
        assert abs(int(r["ok"]) - int(a["ok_ppm"]) + int(b["ok_ppm"])) <= 1
        assert int(r["changed"]) <= min(int(r["groups"]), gain + loss)
        assert int(r["leave_min"]) <= int(r["leave_max"])


def test_reader_paths_and_manuscript():
    from pathlib import Path

    o = read("resize_guard_overlap")[0]
    assert [
        int(o[k])
        for k in (
            "interactions",
            "two_changed",
            "equal_plain_diff",
            "union_outside_declared",
        )
    ] == [0, 0, 0, 0]
    assert int(o["union"]) + int(o["declared_only"]) == 753
    assert int(o["residual"]) + int(o["declared_fail_only_cut"]) + 20 + 753 == int(
        o["count"]
    )
    text = Path("paper/manuscript.md").read_text(encoding="utf8")
    totals = {v["mode"]: v["ok"] for v in read("resize_guard")}
    assert f"passed {totals['emitted']} edits versus {totals['lookup']}" in text
    assert f"Unconditional equality passed {totals['strict']}" in text
    assert f"raised the count to {totals['equal']}" in text
