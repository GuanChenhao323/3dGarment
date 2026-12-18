from trace_motion_limits import compare


def row(a, b):
    scores = {}
    proof = {}
    for k, state in (("direct", a), ("scaled", b)):
        scores[k] = {
            "proof": k,
            "joint": state != "analytic",
            "retained_joint": state == "pass",
        }
        proof[k] = {
            "conversion": {
                s: {
                    "structural": state != "invalid",
                    "bad": [0] if state in (s, "both") else [],
                    "own_bad": [],
                }
                for s in ("mesh", "dxf")
            }
        }
    return {"scores": {"program": scores}, "proof": proof}


def test_routes():
    rows = [
        row("mesh", "pass"),
        row("both", "pass"),
        row("pass", "analytic"),
        row("pass", "pass"),
        row("dxf", "invalid"),
    ]
    y = compare(rows, "program", "scaled", "direct")
    assert (y["before"], y["after"], y["kept"]) == (2, 3, 1)
    assert (
        y["from_mesh"]
        == y["from_both"]
        == y["to_analytic"]
        == y["remaining_invalid"]
        == 1
    )
