"""Recompute the two-layout contrasts and their eligibility for transfer."""

from tests.test_cross_attach_reports import read


def test_cross_projection():
    rows = read("cross_reader_scores")
    t = {(r["group"], r["layout"], r["policy"]): r for r in rows}
    old = {
        (r["group"], r["arm"], r["policy"]): r
        for r in read("supervision_drawing_scores")
    }
    fixed = {
        (r["group"], r["layout"], r["reader"]): r for r in read("cross_attach_scores")
    }
    assert len(t) == len(rows) == 42
    for (group, arm, k), r in t.items():
        assert r["n"] == sum(
            r[f]
            for f in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert r["joint"] <= min(r["verified"], r["full_rule"], r["self_pass"])
        assert r["verified"] <= r["strict"] <= r["t2"]
        assert r["peak_um"] <= 10000 and r["has_commands"] == (k != "raw")
        for field in ("iou_ppm", "f1_ppm", "cd_um"):
            assert r[field] == round(r[field + "_sum"] / r["n"])
        if r["valid"] == r["n"]:
            assert r["over"] == t[group, arm, "raw"]["over"] - r["fixed"] + r["harmed"]
        if k in ("mode", "raw", "equal") or (k == "image" and arm == "height"):
            src = old[group, arm, "predicted" if k == "image" else k]
            for key in (src.keys() & r.keys()) - {"policy"}:
                if k == "raw" and key in (
                    "full_rule",
                    "hits",
                    "plain_hits",
                    "gather_hits",
                    "ease_hits",
                    "self_pass",
                    "joint",
                ):
                    continue
                assert r[key] == src[key]
        if k.startswith("attach_"):
            source = k[7:]
            base = fixed[group, arm, source]
            for key in ("full_rule", "joint", "self_pass", "verified", "hits"):
                assert r[key] == base[key]
            for key in ("full_rule", "hits", "gather_hits", "plain_hits", "ease_hits"):
                assert r[key] == t[group, arm, source][key]
            for key in (
                "iou_ppm_sum",
                "f1_ppm_sum",
                "cd_um_sum",
                "t2",
                "strict",
                "verified",
                "fixed",
                "harmed",
                "peak_um",
            ):
                assert r[key] == t[group, arm, "mode"][key]
    events = read("cross_reader_pairs")
    pairs = {(r["group"], r["contrast"], r["metric"]): r for r in events}
    assert len(pairs) == len(events) == 399
    for (g, name, k), r in pairs.items():
        field = k + "_sum" if k.endswith("_ppm") else k

        def value(h, p, g=g, field=field):
            return t[g, h, p][field]

        if name.startswith("layout_"):
            p = name[7:]
            expected = value("height", p) - value("marginal", p)
        elif name == "interaction":
            expected = (
                value("height", "image")
                - value("height", "mode")
                - value("marginal", "image")
                + value("marginal", "mode")
            )
        elif name == "total":
            expected = value("height", "image") - value("marginal", "mode")
        else:
            h, rest = name.split("_", 1)
            a, b = rest.split("_vs_")
            expected = value(h, a) - value(h, b)
        if k == field and name != "interaction":
            assert expected == r["positive"] - r["negative"]
        assert expected == r["sum"]
        assert r["positive"] + r["negative"] <= r["n"] and r["lo"] <= r["hi"]
        # At a half ppm a floating mean and an integer sum can round in opposite directions.
        numerator = expected * (1000000 if field == k else 1)
        assert 2 * abs(numerator - r["delta"] * r["n"]) <= r["n"]
    gate = read("cross_reader_gate")
    assert {r["layout"] for r in gate} == {"height", "marginal"}
    for r in gate:
        arm = r["layout"]
        a, b, c = (t["all", arm, k] for k in ("image", "mode", "shift"))
        assert r["joint"] == (pairs["all", arm + "_image_vs_mode", "joint"]["lo"] > 0)
        assert r["shift"] == (a["joint"] > c["joint"])
        assert r["verify"] == (a["verified"] >= b["verified"])
        assert r["cut"] == (a["t1_fail"] <= b["t1_fail"])
        assert r["fidelity"] == all(
            a[k] - b[k] >= -2000 * a["n"] for k in ("iou_ppm_sum", "f1_ppm_sum")
        )
        assert r["pass"] == all(
            r[k] for k in ("joint", "shift", "verify", "cut", "fidelity")
        )
        assert r["transfer"] == all(z["pass"] for z in gate)
