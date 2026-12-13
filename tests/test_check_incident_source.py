from check_incident_source import ALL, count, summarize


def test_source_eligibility():
    stats = {
        "marks": dict.fromkeys(
            ["declared", "predicted", "amount_ease", "role_ease", "amount_role"], 0
        ),
        "needed": {"amount": [2]},
    }
    assert not any(count(stats).values())
    stats["marks"].update(declared=1, amount_role=1, amount_ease=1)
    result = count(stats)
    assert result["need_amount"] == result["isolated"] == 1
    assert result["joint"] == result["need_role"] == result["need_ease"] == 0


def test_source_pairing():
    records = [
        {"population": tag, "scores": {m: {"joint": int(m == winner)} for m in ALL}}
        for tag, winner in [
            ("other", "local"),
            ("other", "adjacent"),
            ("modal", "adjacent"),
        ]
    ]
    subset = [r for r in summarize(records) if r["method"] == "adjacent"]
    assert [(r["cases"], r["gain_vs_local"], r["loss_vs_local"]) for r in subset] == [
        (2, 1, 1),
        (1, 1, 0),
    ]
