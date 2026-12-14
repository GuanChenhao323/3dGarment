from draw_garment_modes import choices, components
from grade_garment_modes import ARMS, PAIRS, assess
from train_garment_modes import FITS


def test_prior_and_marginal_are_crossed():
    z = {
        m: {"components": [[m, i] for i in range(4)], "chosen": 2, "marginal": [m, 7]}
        for m in FITS
    }
    v = choices(z)
    assert v["shared"] == v["shared_2"] and v["independent"] == ["independent", 7]
    assert (
        v["shared_marginal"] == ["shared", 7]
        and v["independent_mode"] == v["independent_2"]
    )
    assert len(v) == len(components("shared")) * 2 + 4


def test_rejected_plan_has_no_eligible_components():
    d = {"entry": {"status": "empty"}, "rank": 114}
    g = {
        "design": "toy",
        "support": "seen",
        "signed": 0,
        "gathers": "other",
        "scores": {
            m: {"generation_rejected": 1} for m in ("learned", "table", "equal")
        },
    }
    r = assess((d, g, {"status": "empty"}, {"signed": 0}, None, "test", []))
    assert set(r["scores"]) == set(ARMS)
    assert all(r["scores"][m]["generation_rejected"] == 1 for m in ARMS)
    assert not r["gates"] and not r["fixed"] and len(r["moves"]) == len(PAIRS)
