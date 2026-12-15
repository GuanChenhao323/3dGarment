from tests.test_bundle_graph_search_tables import paired
from tests.test_contact_guidance_tables import index


def test_separate_reference_target_from_selected_address():
    data = index("draft_ease_scores", "support", "method")
    assert len(data) == 25
    for (tag, m), v in data.items():
        assert (
            v["n"]
            == {"all": 388, "selected": 191, "eligible": 56, "outside": 16, "gains": 9}[
                tag
            ]
        )
        assert (
            v["whole"]
            <= v["reached"]
            <= v["eligible"]
            <= v["matched"]
            <= v["selected"]
            <= v["n"]
        )
        assert v["whole"] <= v["complete"]
        assert v["executed"] + v["abstained"] + v["failed"] == v["selected"]
        assert v["moved"] <= v["executed"]
        assert v["own_miss"] <= v["own"] <= v["eligible"]
        if m not in ("repeat", "parent"):
            assert v["reached"] <= v["right_side"]
            assert v["own"] - v["own_miss"] <= v["reached"]
        if tag == "all":
            assert all(
                data["selected", m][f] == x
                for f, x in v.items()
                if f not in ("support", "n")
            )
            for f in ("reached", "whole", "eligible", "right_side", "own", "own_miss"):
                assert data["eligible", m][f] == v[f]
    paired("draft_ease_pairs", data, 40)


def test_same_gains_through_export():
    edit = index("draft_ease_scores", "support", "method")
    table = index("draft_ease_export_scores", "support", "method", "axis")
    assert len(table) == 15
    for (tag, m, s), r in table.items():
        src = edit["gains", m]
        assert r["present"] == src["executed"]
        assert r["clean"] <= r["readable"] <= r["present"] <= r["n"] == 9
        assert r["complete"] <= min(r["cap"], r["all_other"])
        assert r["cap"] <= r["eligible"]
        if r["readable"] == r["present"]:
            assert (
                r["violations"]
                == table[tag, m, "curves"]["violations"] + r["harmed"] - r["repaired"]
            )
        if s == "curves":
            assert r["cap"] == src["reached"]
            assert r["complete"] >= src["whole"]
