from draw_cone import ARMS
from grade_cone import tables
from grade_neutral_joint import EXTRA, METRICS
from grade_port_stream import FIELDS


def test_changed_addresses_and_failed_drawings_stay_in_denominator():
    def case(i):
        scores = {
            k: dict.fromkeys((*FIELDS, *EXTRA, "pre_um", "end_um", *METRICS), 0)
            for k in ARMS
        }
        proof = {k: {"initial": {"correspondence": [{"gt": 1}]}} for k in ARMS}
        scores["interval"]["verified"] = 1
        if i == 1:
            proof["equal"]["initial"]["correspondence"][0]["gt"] = 2
        if i == 2:
            proof["equal"]["initial"] = None
            scores["equal"]["generation_rejected"] = 1
        return {"scores": scores, "proof": proof, "tags": ["all"]}

    data = tables([case(i) for i in range(3)])
    equal = next(s for s in data["scores.csv"] if s["method"] == "equal")
    assert equal["n"] == 3 and equal["generation_rejected"] == 1
    z = next(s for s in data["matching.csv"] if s["control"] == "equal")
    assert z["same"] == z["gained"] == 1
    y = next(
        s
        for s in data["pairs.csv"]
        if s["control"] == "equal" and s["metric"] == "verified"
    )
    assert y["higher"] == 3


def test_cannot_hide_large_motion_behind_a_small_final_step():
    import pytest
    from cone_decisions import validate

    s = dict.fromkeys((*FIELDS, *EXTRA, "pre_um", "end_um", *METRICS), 0)
    s.update(valid=1, pre_um=15000, end_um=25001, peak_um=10000)
    validate(dict.fromkeys(ARMS, s))
    with pytest.raises(ValueError, match="motion"):
        validate(dict.fromkeys(ARMS, s | {"end_um": 25002}))
