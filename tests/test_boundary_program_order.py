from itertools import product

from experiments.structure.boundary_program_order import transitions


def test_every_transition_once():
    pairs = list(product(range(5), repeat=2))
    t = transitions(pairs)
    for direction in ("gain", "loss"):
        assert all(
            t[direction + "_" + k] == 1 for k in ("kind", "side", "value", "full")
        )
    assert (t["kept"], t["kept_gain"], t["kept_loss"], t["neither"]) == (16, 3, 3, 1)


def test_stage_direction():
    r = transitions([(0, 1), (3, 0), (0, 2), (0, 4), (1, 4), (3, 2)])
    assert (
        r["gain_kind"]
        == r["loss_value"]
        == r["gain_side"]
        == r["gain_full"]
        == r["kept_gain"]
        == 1
    )
    assert r["kept_loss"] == r["loss_kind"] == 0
