import pytest
from selective_gathers import decide

G = ["gather", ["b", 1], ["a", 0], 1.25]
E = ["seam_equal", ["d", 0], ["c", 1]]


def test_agreement_ignores_amount_and_additional_lookup_gathers():
    assert decide([G, E], [[*G[:3], 1.4], ["gather", *E[1:], 2]], [3, 0]) == {
        "agreement": 1,
        "feasible": 1,
        "both": 1,
    }


@pytest.mark.parametrize(
    "other",
    [["seam_equal", *G[1:3]], ["gather", G[2], G[1], 1.25], ["ease", *G[1:3], 0.2]],
)
def test_veto_disagreement_even_if_feasible(other):
    assert decide([G], [other], [0]) == {"agreement": 0, "feasible": 1, "both": 0}


def test_feasible_tests_every_operation():
    assert decide([G, E], [G, E], [0, 3.000001]) == {
        "agreement": 1,
        "feasible": 0,
        "both": 0,
    }
    assert decide([], [], [])["feasible"] == 0
    for bad in ([], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            decide([G], [G], bad)
