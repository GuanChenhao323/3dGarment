from tests.test_completed_tables import rows


def index(name, *fields):
    data = rows(name)
    lookup = {tuple(r[f] for f in fields): r for r in data}
    assert len(lookup) == len(data)
    return lookup


def test_contact_structure_controls():
    a = index("guided_contact_plans", "support", "method")
    assert len(a) == 16
    for (tag, m), r in a.items():
        assert (
            r["signed"]
            <= r["unsigned"]
            <= r["graph"]
            <= r["all_counts"]
            <= r["count"]
            <= r["drawn"]
            <= r["n"]
        )
        assert r["graph"] <= r["beam_graph"] <= r["beam_count"] <= r["drawn"]
        if tag == "all":
            assert r["n"] == 388
            for k, v in r.items():
                if type(v) == int:
                    assert a["seen", m][k] + a["unseen", m][k] == v
    for r in rows("guided_contact_contrasts"):
        tag, key = r["support"], r["metric"]
        assert (
            a[tag, r["control"]][key] + r["gain"] == a[tag, "guided"][key] + r["loss"]
        )
    for r in rows("guided_contact_heads"):
        assert r["n"] == a[r["support"], "original"]["n"]
        assert r["n"] - r["exact"] <= r["absolute"]
    u = index("guided_contact_split", "support", "method")
    for tag in ("all", "seen", "unseen"):
        for m, b in (("base", "original"), ("both", "guided")):
            for k, v in u[tag, m].items():
                if type(v) == int:
                    assert a[tag, b][k] == v
    for r in rows("guided_contact_split_pairs"):
        tag, key = r["support"], r["metric"]
        assert (
            u[tag, r["control"]][key] + r["gain"]
            == u[tag, r["method"]][key] + r["loss"]
        )
        assert r["same_choice"] + r["gain"] + r["loss"] <= r["n"]


def test_same_inputs_and_reused_metrics():
    plans = index("guided_contact_plans", "support", "method")
    old = index("count_reserve_scores", "support", "stage", "method")
    outcomes = index("guided_contact_scores", "support", "stage", "method")
    levels = index("guided_contact_choices", "support", "stage")
    assert len(levels) == 8 and len(outcomes) == 32
    for (tag, stage), r in levels.items():
        for k in (
            "count",
            "graph",
            "drawn",
            "beam_count",
            "beam_graph",
            "unsigned",
            "signed",
            "n",
        ):
            assert r[k] == plans[tag, stage][k]
    for (tag, stage, m), r in outcomes.items():
        if tag != "changed" and stage == "original":
            assert r == old[tag, stage, m]
        assert r["verified"] <= r["complete"] <= levels[tag, stage]["graph"]
        assert r["self_verified"] <= min(r["self"], r["verified"])
        assert r["n"] == levels[tag, stage]["drawn"] + r["generation_rejected"]
    for r in rows("guided_contact_pairs"):
        t, m, k = r["support"], r["method"], r["metric"]

        def value(stage, tag=t, method=m, key=k):
            return (
                levels[tag, stage]
                if method == "levels"
                else outcomes[tag, stage, method]
            )[key]

        assert value("original") + r["gain"] == value("guided") + r["loss"]


def test_terminal_choices_and_independent_verification():
    views = index("guided_contact_scores", "support", "stage", "method")
    z = index("contact_selection_execution", "support", "stage", "method")
    assert len(z) == 72
    for (t, s, m), r in z.items():
        assert r["self_joint"] <= r["joint"] <= r["verified"] <= r["complete"]
        if (t, s, m) in views:
            assert all(r[k] == v for k, v in views[t, s, m].items())
        if t == "all":
            for k in (
                "n",
                "complete",
                "verified",
                "t2",
                "self",
                "joint",
                "self_joint",
                "over",
                "matched",
            ):
                assert r[k] == sum(
                    z[tag, s, m][k] for tag in ("none", "modal", "other")
                )
    for r in rows("contact_selection_effects"):
        tag, m, k = r["support"], r["method"], r["metric"]
        assert (
            z[tag, r["control"], m][k] + r["gain"]
            == z[tag, r["stage"], m][k] + r["loss"]
        )
    trace = index("contact_change_trace", "support", "method", "stage")
    for (t, s, k), r in trace.items():
        assert r["different"] == 0
        assert r["both_gain"] == r["learned_gain"] == r["equal_gain"]
        assert r["both_loss"] == r["learned_loss"] == r["equal_loss"]
        if k == "all":
            for name, value in r.items():
                if type(value) == int:
                    assert value == sum(
                        trace[t, s, subset][name]
                        for subset in ("gain", "loss", "retained", "missing")
                    )
            assert r["verified"] == z[t, s, "learned"]["verified"]
            assert r["self_joint"] == z[t, s, "learned"]["self_joint"]
            assert (
                r["verified"] - z[t, s, "equal"]["verified"]
                == r["rule_gain"] - r["rule_loss"]
            )


def test_figure_is_generated_from_scores():
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from scripts.plot_contact_guidance import render

    file = Path(__file__).resolve().parents[1] / "paper/contact_guidance.svg"
    assert file.read_text(encoding="utf8") == render()
    ET.fromstring(render())
