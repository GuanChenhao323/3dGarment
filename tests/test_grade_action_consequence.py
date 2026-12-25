from experiments.structure import grade_action_consequence as m


def test_score():
    a = ["gather", 0, 1.5]
    b = ["gather", 1, 1.2]
    t = {0: ("ease", 0), 1: ("gather", 2), 2: ("gather", 1), 3: ("seam_equal", 0)}
    z = m.score([a, a, 0, 0, b], t, {0: 0, 1: 2}, None)
    assert (
        z["ease"]
        == z["miss"]
        == z["reverse"]
        == z["correct"]
        == z["unmatched_gather"]
        == 1
    )
    assert (
        not z["geometry"] and not z["signed"] and not z["removed"] and not z["useful"]
    )
    v = m.score([0, b, a, 0], t, {0: 0, 1: 2}, [[1, 1, 1.2, 100], [2, 0, 1.5, 80]])
    assert v["removed"] == v["useful"] == v["geometry"] == v["amounts"] == 1


def test_safeguards():
    a = {
        k: {
            "ease": 100,
            "correct": 9729,
            "geometry": 173,
            "amounts": 147,
            "signed": 231,
            "useful": 63,
        }
        for k in m.ARMS
    }
    assert not m.gate(a)["advance"]
    a["local"]["ease"] = 99
    assert m.gate(a)["advance"]
    a["permuted"]["signed"] = 232
    assert not m.gate(a)["advance"]
