"""Verify public transfer results without accessing external images or labels."""

from tests.test_completed_tables import rows


def indexed(name, *keys):
    data = rows("external_" + name)
    idx = {tuple(r[k] for k in keys): r for r in data}
    assert len(idx) == len(data)
    return idx


def test_external_grading():
    transfer = indexed("transfer", "support", "input", "method")
    for arm in ("original", "foreground"):
        counts = indexed(arm + "_capacity", "support")
        scores = indexed(arm + "_scores", "support", "method")
        assert (len(counts), len(scores)) == (8, 48)
        for (s,), row in counts.items():
            n = 112 if s == "all" else 16
            assert n == row["n"] == row["reference"] == row["roundtrip"]
            assert (
                row["exact"]
                <= row["beam_exact"]
                <= row["beam_both_counts"]
                <= row["beam_panel_count"]
                <= n
            )
            for m in ("raw", "post", "fixed", "equal", "separate", "shift"):
                v = scores[s, m]
                assert v["n"] == n == v["ok"] + v["rejected"] + v["failed"]
                assert v["matched"] <= min(row["gt_links"], v["generated_links"])
                if m == "shift":
                    continue
                t = transfer[s, arm, m]
                assert t["target_panels"] == row["gt_panels"]
                assert t["hits"] == row["panel_count"]
                assert t["links"] == v["matched"]
                assert t["f1_ppm"] == v["f1_ppm"]
                assert 0 <= t["balanced_ppm"] <= t["iou_ppm"] == v["iou_ppm"]
        diffs = rows("external_" + arm + "_contrasts")
        assert len(diffs) == 64
        for r in diffs:
            a, b = (scores[r["support"], r[k]] for k in ("method", "control"))
            assert r["higher"] + r["lower"] + r["tied"] == r["n"] == a["n"]
            assert abs(a[r["metric"]] - b[r["metric"]] - r["ppm"]) <= 1


def test_transfer_pairs():
    t = indexed("transfer", "support", "input", "method")
    d = indexed("transfer_moves", "support", "method", "metric")
    assert (len(t), len(d)) == (90, 180)
    for (s, m, k), row in d.items():
        a, b = (t[s, arm, m] for arm in ("original", "foreground"))
        n = {"all": 112, "later": 105}.get(s, 16)
        assert a["n"] == b["n"] == row["n"] == n
        assert a["target_panels"] == b["target_panels"]
        assert row["higher"] + row["lower"] + row["tied"] == n
        if k == "panel_error":
            assert b[k] - a[k] == row["total"]
        else:
            assert abs((b[k] - a[k]) * n - row["total"]) <= n
    for (s, arm, m), v in t.items():
        if s == "all":
            for k in (
                "target_panels",
                "output_panels",
                "hits",
                "excess",
                "links",
                "panel_error",
            ):
                assert (
                    sum(
                        r[k]
                        for (f, a, p), r in t.items()
                        if a == arm and p == m and f not in ("all", "later")
                    )
                    == v[k]
                )
