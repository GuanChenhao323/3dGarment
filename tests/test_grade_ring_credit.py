from experiments.structure import grade_ring_credit as g


def test_gate_needs_both_controls_and_real_budget():
    a = {m: {"first_exact": 187, "first_amount": 75, "unknown": 0} for m in g.src.ARMS}
    b = {"pair": {"support": 10}}
    a["pair"].update(first_exact=192, first_amount=80)
    assert g.gate(a, b)
    for m in ("single", "plain"):
        a[m]["first_amount"] = 80
        assert not g.gate(a, b)
        a[m]["first_amount"] = 75
    b["pair"]["support"] = 9
    assert not g.gate(a, b)


def test_unlimited_gain_is_paired():
    part = []
    for i in range(4):
        extra = {k: {"supported": int(i == 0)} for k in g.LARGE}
        extra["pair"]["supported"] = int(i in (1, 2))
        part.append({"group": i, "extra": extra})
    row = next(r for r in g.compare(part, "all") if r["method"] == "pair")
    assert row["supported"] == row["gain"] == 2 and row["loss"] == 1
