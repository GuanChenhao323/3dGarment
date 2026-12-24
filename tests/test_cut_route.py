from collections import Counter
from unittest.mock import patch

import pytest

from experiments.structure import cut_route as route


def test_priorities_compare_cut_pass_only():
    assert route.priorities("e", "l", [], []) == ("e", "l")
    assert route.priorities("e", "l", [1, 1], [2]) == ("e", "l")
    assert route.priorities("e", "l", [1], []) == ("l", "l")
    assert route.priorities("e", "l", [], [1]) == ("e", "e")


def test_live_selection_only_projects_once():
    with (
        patch.object(route, "drafts", return_value=(None, None, [1], [])),
        patch.object(route, "solve", return_value={"selected": "answer"}) as fn,
    ):
        assert route.project_once("e", "l", [0]) == ("late", "answer")
        fn.assert_called_once_with("l", {"selected": [0]})


def test_new_failures_rejected_on_replay():
    with (
        patch.object(route.src.solver, "restore", return_value=None),
        patch.object(
            route, "failures", return_value=Counter({("panel", "spike", 0, None): 1})
        ),
        pytest.raises(ValueError, match="Introduced"),
    ):
        route.final_issues(None, {"status": "ok", "step": {}}, Counter(), True)


def test_no_unrecorded_failed_solution():
    with pytest.raises(ValueError, match="missing"):
        route.final_issues(None, {"status": "failed"}, Counter(), False)
