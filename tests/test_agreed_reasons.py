from grade_agreed_values import transitions


def test_losing_instruction_before_physical_failure():
    yes = dict.fromkeys(("remap", "length", "role", "amount", "own"), True)
    t = {
        "agreed": True,
        "kind": "gather",
        "nonmodal": True,
        "E": yes,
        "P": {**yes, "length": False, "amount": False},
    }
    rows = transitions([t, {**t, "P": yes, "E": {**yes, "remap": False}}])
    assert rows[0]["instruction"] == rows[1]["mapping"] == 1
    assert rows[2]["wins"] == 1 and rows[4]["wins"] == 0
