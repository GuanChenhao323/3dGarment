from experiments.structure.evaluate_join_counts import (
    ALL,
    counts,
    decision,
    diagnostics,
)
from experiments.structure.join_counts import Contact


def test_loop_and_reversed_order():
    truth = (
        {"p": 4, "q": 3},
        [(("p", 0), ("q", 0), 1), (("q", 1), ("p", 1), 1), (("p", 2), ("p", 3), 0)],
    )
    assert counts(truth) == {("p", "q"): 2, ("p", "p"): 1}
    c = Contact([[["p", "q"], [1, 2], [3, 1]]])
    row = {
        "contact": [1],
        "plans": {m: {} for m in ALL},
        "modes": {"frequency": [1], "shift": [1], "predicted": [2]},
    }
    old = {"scores": {"bundles": {"incidence": 0}}}
    d = diagnostics(truth, row, c, old)
    assert d["local"]["unknown_pair"] == d["local"]["frequency_gain"] == 1
    assert d["local"]["predicted_dropped"] == d["local"]["frequency_gain_absent"] == 1
    assert d["local"]["predicted_kept"] == 0
    assert d["detail"]["predicted"]["miss"] == 2


def test_promotion_requires_both_gates():
    d = {
        (t, m): {"incidence": 6 if t == "novel" else 297, "full": 107, "oriented": 6}
        for t in ("novel", "all")
        for m in ALL
    }
    d["novel", "predicted"]["incidence"] = 8
    d["all", "predicted"]["incidence"] = 302
    assert decision(d) == {"benefit": 1, "promote": 1}
    d["all", "shift"]["incidence"] += 1
    assert decision(d) == {"benefit": 0, "promote": 0}
