from agreed_transitions import count


def test_different_causes_of_same_local_win():
    ok = dict.fromkeys(("remap", "length", "role", "amount", "own"), True)
    targets = [
        {
            "kind": "gather",
            "nonmodal": True,
            "changed": k == "amount",
            "X": ok,
            "P": {**ok, k: False},
        }
        for k in ("amount", "remap", "length", "own")
    ]
    totals = count(targets)
    assert totals[0]["strict_wins"] == 4 and totals[0]["fixed_wins"] == 3
    assert totals[0]["instruction_wins"] == totals[0]["mapping"] == 1
    assert totals[1]["strict_wins"] == 0 and totals[2]["strict_wins"] == 1
