from experiments.structure.short_wiring import ARMS, first_hit, select


def test_shortening():
    assert 0.27 <= first_hit(0.5, lambda x: x >= 0.27) < 0.270000001
    assert first_hit(0.25, lambda x: x >= 0.27) == 0.25
    assert first_hit(0.5, lambda x: True) == 0


def test_selection_respects_order_and_guard():
    costs = dict.fromkeys(ARMS)
    assert select(costs) == "original"
    costs.update(short=6, boundary=6)
    assert select(costs) == "short"
    costs.update(original=4)
    assert select(costs) == "original"
