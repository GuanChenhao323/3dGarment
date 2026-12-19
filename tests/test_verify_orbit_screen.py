import pytest
from verify_orbit_screen import ARMS, GATES, decide


def eligible():
    scores = [
        {k: dict.fromkeys((m for m, _, _ in GATES), 0) for k in ARMS}
        for _ in range(500)
    ]
    scores[0]["adaptive"].update(complete=1, verified=1)
    return scores


@pytest.mark.parametrize("metric,base,minimum", GATES)
def test_individual_veto(metric, base, minimum):
    scores = eligible()
    assert all(g["passed"] for g in decide(scores))
    if metric == "t1_fail":
        scores[1]["adaptive"][metric] = 1
    else:
        scores[1][base][metric] = 1
    veto = [g for g in decide(scores) if not g["passed"]]
    assert len(veto) == 1
    assert (veto[0]["metric"], veto[0]["control"], veto[0]["oriented_diff"]) == (
        metric,
        base,
        minimum - 1,
    )


def test_incomplete_screen():
    with pytest.raises(ValueError):
        decide(eligible()[1:])
