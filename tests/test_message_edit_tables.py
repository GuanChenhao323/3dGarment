from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_request_positions_and_denominators():
    counts = index("bundles_messages_counts", "method")
    assert len(counts) == 3 and all(
        r["n"] == r["valid"] == 388 and r["requests"] == 10835 for r in counts.values()
    )
    out = index("bundles_response_scores", "method")
    effects = index("bundles_response_pairs", "support")
    for (role,), r in out.items():
        u = effects[role,]
        assert u["n"] == r["n"] == u["higher"] + u["lower"] + u["tied"] == 388
        assert r["requests"] == r["paired"]
        assert r["active_pass"] - r["muted_pass"] == r["gain"] - r["loss"]
        assert u["ppm"] == round(1e6 * (r["gain"] - r["loss"]) / r["n"])
        assert 0 <= r["gain"] + r["loss"] <= r["paired"]
    for k in (
        "requests",
        "paired",
        "active_pass",
        "muted_pass",
        "gain",
        "loss",
        "active_um",
        "muted_um",
    ):
        assert (
            sum(out[x,][k] for x in ("seam_equal", "ease", "gather")) == out["all",][k]
        )


def test_numeric_edit_does_not_hide_absence_or_repeat_effect():
    r = index("bundles_amount_edit_scores", "support")
    assert (
        r["all",]["ok"]
        == index("bundles_response_scores", "method")["gather",]["present"]
    )
    for (tag,), v in r.items():
        assert v["n"] == sum(v[k] for k in ("ok", "absent", "rejected", "invalid"))
        assert v["n"] == {"all": 388, "unseen": 76, "new_graph": 34}[tag]
        assert v["up"] + v["down"] <= v["ok"]
        assert v["half"] <= v["up"]
        assert v["recovered"] <= v["fresh"] <= v["valid_before"] <= v["ok"]
        assert v["new_pass"] - v["hold_pass"] == v["gain"] - v["loss"]
    for v in rows("bundles_execute_edit_scores"):
        src = r[v["support"],]
        assert v["n"] == src["n"]
        assert v["selected"] <= src["ok"]
        assert v["gain"] - v["loss"] == v["edit_new_pass"] - v["repeat_new_pass"]
        if v["method"] == "eligible":
            assert v["selected"] == src["ok"]
        else:
            assert v["method"] == "fresh" and not v["hold_ok"]
            assert v["parent_ok"] == v["selected"]
        for arm in ("repeat", "edit"):
            assert (
                v[arm + "_all_requests"]
                <= v[arm + "_new_pass"]
                <= v["selected"] - v[arm + "_failed"]
            )


def test_independent_selection_and_reference_effects():
    raw = index("bundles_amount_edit_scores", "support")
    grouped = index("bundles_audit_edit_counts", "support")
    scores = index("bundles_audit_edit_scores", "support", "method")
    for (tag,), r in grouped.items():
        assert r["n"] == raw[tag,]["n"]
        assert sum(v for k, v in r.items() if k not in ("support", "n")) == r["n"]
        for k in ("absent", "invalid", "rejected"):
            assert r[k] == raw[tag,][k]
        if r["stable"]:
            assert scores[tag, "stable"]["selected"] == r["stable"]
    for (tag, group), r in scores.items():
        assert r["selected"] <= grouped[tag,]["stable"]
        assert r["edit_hit"] - r["repeat_hit"] == r["gain"] - r["loss"]
        if group.endswith("fresh"):
            assert r["before"] == r["selected"] and not r["hold"]
        for m in ("repeat", "edit"):
            assert (
                r[m + "_full"]
                <= r[m + "_hit"]
                <= r[m + "_same"]
                <= r["selected"] - r[m + "_failed"]
            )


def test_edit_export_and_crossed_native_meshes():
    native = index("bundles_trace_edit_scores", "method")
    crossed = index("bundles_transport_edit_scores", "arm", "method")
    assert len(native) == 3 and len(crossed) == 4
    for (arm,), r in native.items():
        assert r["simulation"] == r["dxf_ok"] == r["rest_ok"] == 1
        assert r["frames"] == 240 and r["correct"] == r["complete"] == 1
        assert (
            (r["curve_um"] <= 3000)
            == (r["dxf_um"] <= 3000)
            == (r["rest_um"] <= 3000)
            == (arm == "edit")
        )
    for (source, shape), r in crossed.items():
        assert r["vertices"] == native[source,]["vertices"]
        assert r["frames"] == 240 and r["min_angle_mdeg"] > 0
        assert (r["rest_um"] <= 3000) == (shape == "edit")
        if source == shape:
            assert all(
                r[k] == native[source,][k]
                for k in r
                if k not in ("arm", "min_angle_mdeg")
            )
    changes = [
        crossed[k, "edit"]["final_intersection"]
        - crossed[k, "parent"]["final_intersection"]
        for k in ("parent", "edit")
    ]
    assert changes[0] > 0 > changes[1]
