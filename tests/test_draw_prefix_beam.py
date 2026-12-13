from draw_prefix_beam import paths, render_choice


def test_identical_paths_reuse_outputs():
    a, b = {"actions": [1, 2]}, {"actions": [3, 4]}
    picks, plan = paths({"one": [a], "beam": [a, b], "picks": {"sum": 0, "mean": 1}})
    assert picks == {"sum": "prefix", "mean": "mean"} and plan == {"mean": b["actions"]}
    picks, plan = paths({"one": [a], "beam": [b], "picks": {"sum": 0, "mean": 0}})
    assert picks["mean"] == "sum" and len(plan) == 1


def test_failed_search_does_not_fall_back_to_valid_prefix():
    picks, plan = paths(
        {"one": [{"actions": [1]}], "beam": [], "picks": {"sum": None, "mean": None}}
    )
    assert "prefix" not in picks.values()
    assert (
        render_choice(None, None, None, None, plan["sum"], 1, 1.1)["drawing"]["status"]
        == "limit"
    )
