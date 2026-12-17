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
