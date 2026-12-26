"""Recompute the S246 drawing comparisons and the additive T2 decomposition."""

from tests.test_height_drawing_reports import check_effect, check_stages, read


def test_report_coverage():
    prior = {(r["group"], r["arm"]): r for r in read("supervision_scores")}
    old = {
        (r["group"], r["policy"]): r
        for r in read("height_drawing_scores")
        if r["arm"] == "height"
    }
    rows = read("supervision_drawing_scores")
    assert len(rows) == 42
    seen = set()
    for r in rows:
        g, k, p = r["group"], r["arm"], r["policy"]
        assert (g, k, p) not in seen
        seen.add((g, k, p))
        if k == "height":
            assert r == old[g, p]
        if k in ("direct", "marginal"):
            assert p != "predicted"
        check_stages(r, prior[g, k])


def test_all_comparisons():
    t = {
        (r["group"], r["arm"], r["policy"]): r
        for r in read("supervision_drawing_scores")
    }
    pairs = read("supervision_drawing_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["arm"], r["policy"], r["metric"]) for r in pairs})
        == 354
    )
    for r in pairs:
        g, k, p = r["group"], r["arm"], r["policy"]
        check_effect(r, t[g, "height", "predicted"], t[g, k, p])
    lower = {
        (r["arm"], r["policy"]): r["lo"]
        for r in pairs
        if r["metric"] == "joint" and r["group"] == "all"
    }
    a, b, c = (
        t["all", "height", "predicted"],
        t["all", "direct", "raw"],
        t["all", "direct", "mode"],
    )
    flags = {
        "direct": int(lower["direct", "mode"] > 0),
        "marginal": int(lower["marginal", "mode"] > 0),
        "height_mode": int(a["joint"] > t["all", "height", "mode"]["joint"]),
        "shuffled": int(a["joint"] > t["all", "shuffled", "predicted"]["joint"]),
        "verified": int(a["verified"] >= c["verified"]),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(
            min(a[k] - b[k] for k in ("iou_sum", "f1_sum")) >= -2000 * b["n"]
        ),
    }
    assert read("supervision_drawing_gate") == [
        {**flags, "benefit": int(all(flags.values()))}
    ]


def test_total_change_by_stage():
    t = {
        (r["group"], r["arm"], r["policy"]): r
        for r in read("supervision_drawing_scores")
    }
    rows = read("supervision_drawing_t2")
    assert len(rows) == 12
    for g in ("all", "unseen", "novel"):
        steps = {r["metric"]: r for r in rows if r["group"] == g}
        a = t[g, "direct", "raw"]
        b, c, d = [t[g, "height", p] for p in ("raw", "mode", "predicted")]
        for name, x, y in (
            ("layout", b, a),
            ("lookup", c, b),
            ("reader", d, c),
            ("total", d, a),
        ):
            check_effect({**steps[name], "metric": "t2"}, x, y)
        assert (
            abs(
                sum(steps[k]["delta"] for k in ("layout", "lookup", "reader"))
                - steps["total"]["delta"]
            )
            <= 2
        )


def test_plan_and_instruction_partition():
    rows = read("supervision_drawing_overlap")
    pairs = read("supervision_drawing_pairs")
    for k, policy in (
        ("direct", "mode"),
        ("marginal", "mode"),
        ("shuffled", "predicted"),
    ):
        s = [r for r in rows if r["control"] == k]
        assert len(s) == 4 and sum(r["n"] for r in s) == 500
        for r in pairs:
            if (
                r["group"] != "all"
                or r["arm"] != k
                or r["policy"] != policy
                or r["metric"]
                not in ("t2", "verified", "joint", "full_rule", "self_pass")
            ):
                continue
            for m, axis in (("gain", "higher"), ("loss", "lower")):
                assert sum(x[r["metric"] + "_" + m] for x in s) == r[axis]
                assert not any(
                    x[r["metric"] + "_" + m]
                    for x in s
                    if x["comparison"] == "identical"
                )


def test_published_comparison():
    from pathlib import Path

    article = (
        Path(__file__).resolve().parents[1] / "docs/height-supervision-drawings.md"
    ).read_text(encoding="utf-8")
    s = {
        (x["arm"], x["policy"]): x
        for x in read("supervision_drawing_scores")
        if x["group"] == "all"
    }
    labels = {
        "lookup": "mode",
        "equality": "equal",
        "emitted": "predicted",
        "raw": "raw",
    }
    count = 0
    for line in article.splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) != 9 or cells[0].split(" ")[0] not in (
            "Height",
            "Direct",
            "Shuffled",
            "Marginal",
        ):
            continue
        arm, key = cells[0].lower().split()
        d = s[arm, labels[key]]
        expected = [
            str(d[j]) if key != "raw" or j not in ("joint", "full_rule") else "—"
            for j in ("complete", "t2", "verified", "full_rule", "joint", "t1_fail")
        ] + ["." + str(d[j]).zfill(6) for j in ("iou_ppm", "f1_ppm")]
        assert cells[1:] == expected
        count += 1
    assert count == 9
