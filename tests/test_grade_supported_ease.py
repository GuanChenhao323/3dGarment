from grade_supported_ease import decision, score_row


def test_partial_cannot_pass():
    a = score_row(set(), [[4, 7, 1], [8, 2, 5]], False, {1}, {0, 1})
    assert (a["pass"], a["gain_early"], a["excess_nm"], a["edge_nm"]) == (0, 2, 12, 9)


def test_transfers_separate_harm_and_gain():
    a = score_row({2}, [], True, {1}, {1, 2})
    assert a["gain_base"] == a["loss_base"] == a["gain_early"] == 1
    assert a["loss_early"] == a["pass"] == 0


def test_no_location_credit_for_ties_or_extra_material_error():
    a = {"bad": 3, "pass": 1, "edge_nm": 2, "excess_nm": 6}
    data = {"supported": a, "no_ease": a, "uniform": dict(a)}
    pairs = [
        {"control": k, "metric": m, "hi": -1, "group_hi": -1}
        for k, m in [("early", "bad"), ("no_ease", "excess_nm")]
    ]
    assert (
        decision(data, pairs)["proceed"] == 1 and not decision(data, pairs)["location"]
    )
    data["uniform"]["bad"] = 4
    assert decision(data, pairs)["location"]
    data["uniform"]["excess_nm"] = 5
    assert not decision(data, pairs)["location"]
    pairs[0]["group_hi"] = 0
    assert not decision(data, pairs)["proceed"]
