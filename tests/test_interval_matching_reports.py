"""Verify the S104 and S105 aggregates on all cohorts."""

from tests.test_boundary_beam_reports import read


def test_intervals():
    rows = read("free_intervals")
    assert len(rows) == 14
    for r in rows:
        n = int(r["n"])
        assert n == sum(int(r[t]) for t in ("same", "subdivision", "position"))
        assert int(r["collapsed"]) == n - int(r["position"]) + int(
            r["rescued_position"]
        )
        assert int(r["exact"]) == int(r["same"]) + int(r["rescued_count"])
        assert int(r["isolated"]) == 0
    new = [r for r in rows if r["subset"] == "new_verified"]
    assert sum(int(r["n"]) for r in new) == 13
    assert sum(int(r["subdivision"]) for r in new) == 12
    assert sum(int(r["position"]) for r in new) == 0
    pairs = read("free_interval_pairs")
    base = {
        (r["matching"], r["metric"]): r
        for r in read("sewn_contrasts")
        if r["control"] == "geometry_procedure"
    }
    for r in pairs:
        b = base["original" if r["mode"] == "old" else "sewn", r["metric"]]
        assert all(b[f] == r[f] for f in ("left", "right", "gain", "loss", "n"))


def test_matching_screen():
    data = read("interval_matching")
    idx = {(r["drawing"], r["subset"], r["mode"]): r for r in data}
    assert len(idx) == len(data) == 60
    for (arm, sub, mode), r in idx.items():
        assert (
            int(r["present"])
            <= int(r["signed"])
            <= int(r["complete"])
            <= int(r["tested"])
            <= int(r["n"])
        )
        for ctrl in ("original", "arc", "runs"):
            gain, loss = int(r[ctrl + "_gain"]), int(r[ctrl + "_loss"])
            assert gain - loss == int(r["complete"]) - int(
                idx[arm, sub, ctrl]["complete"]
            )
            assert gain + loss <= int(r[ctrl + "_changed"]) <= int(r["tested"])
        if sub == "all":
            assert r["n"] == "500"
        if sub == "unseen":
            assert r["n"] == "111"


def test_secondary_scores():
    scores = read("interval_scores")
    q = {(r["method"], r["subset"], r["metric"]): r for r in scores}
    assert len(scores) == len(q) == 175
    match = {
        (r["drawing"], r["subset"]): r
        for r in read("interval_matching")
        if r["mode"] == "runs"
    }
    base = {r["method"]: r for r in read("paired8_lookup_scores")}
    for (m, t, f), r in q.items():
        assert int(r["gain"]) - int(r["loss"]) == int(r["left"]) - int(r["right"])
        if t == "all":
            assert r["right"] == base[m][f]
        assert (
            int(q[m, t, "joint"]["left"])
            <= int(q[m, t, "verified"]["left"])
            <= int(q[m, t, "strict"]["left"])
            <= int(q[m, t, "complete"]["left"])
        )
        if f == "complete":
            assert r["left"] == match[m.split("_")[0], t]["complete"]
    contrast = read("interval_contrasts")
    assert len(contrast) == 12
    for r in contrast:
        k = "left" if r["mode"] == "runs" else "right"
        for side, m in (("left", "program_emitted"), ("right", r["control"])):
            assert r[side] == q[m, "all", r["metric"]][k]
        assert int(r["gain"]) - int(r["loss"]) == int(r["left"]) - int(r["right"])


def test_manuscript_counts():
    matches = {
        (r["drawing"], r["subset"], r["mode"]): r for r in read("interval_matching")
    }
    scores = {
        (r["method"], r["subset"], r["metric"]): r for r in read("interval_scores")
    }
    for arm, method, matches_n, new_passes in (
        ("geometry", "geometry_procedure", "152", "5"),
        ("program", "program_emitted", "138", "8"),
    ):
        assert matches[arm, "all", "runs"]["complete"] == matches_n
        assert int(matches[arm, "all", "dense"]["runs_changed"]) == 0
        assert int(matches[arm, "unseen", "runs"]["complete"]) == 0
        assert scores[method, "new_verified", "verified"]["left"] == new_passes
        assert int(scores[method, "all", "verified"]["loss"]) == 0
