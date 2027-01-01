from experiments.structure.draw_gather_answer import adapt, ask, timing
from experiments.structure.grade_gather_answer import decision


def test_decision_requires_joint_cut_and_fidelity():
    h = {
        "n": 500,
        "verified": 103,
        "t2": 164,
        "t1_fail": 86,
        "iou_ppm_sum": 370000000,
        "f1_ppm_sum": 380000000,
    }
    assert decision(h, h, 1)["recommend"]
    assert not decision(h, h, 0)["recommend"]
    for k, loss in [
        ("verified", -1),
        ("t2", -1),
        ("t1_fail", 1),
        ("iou_ppm_sum", -1000001),
        ("f1_ppm_sum", -1000001),
    ]:
        assert not decision({**h, k: h[k] + loss}, h, 1)["recommend"]


def test_draw_uses_only_number_and_frozen_destinations(monkeypatch):
    ops = [["gather", 0, 1.20], ["gather", 1, 1.25], 0]
    query = {"query": 0, "tied": [0], "all": [0, 1], "input": {ask.HEIGHT: "h"}}
    sig = {ask.HEIGHT: "h", ask.STUDY: "q"}
    p = {"stitches": [1, 2, 3], "operations": ops}
    monkeypatch.setattr(timing, "inputs", lambda *_: (p, p, {}, None))

    def draw(answer, reader):
        data = [{}, {"input": {}}, {}, {}, query, {"input": sig, "value": answer}]
        return adapt(data, sig, reader)[2]

    assert draw(None, "all") == ops
    assert draw(1.7, "tied")[1] == ops[1]
    assert draw(1.7, "all") == [["gather", 0, 1.7], ["gather", 1, 1.7], 0]
