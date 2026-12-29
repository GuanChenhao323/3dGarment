from experiments.structure.incident_interventions import compare


def test_controlled_difference_retains_losses_and_interaction():
    def row(i, a, b, x, y):
        return {
            "group": i,
            "scores": {"original": {"joint": a}, "exact": {"joint": x}},
            "height": {"original": b, "exact": y},
            "changed": int(i > 0),
        }

    orig, exact, interaction = compare(
        [row(0, 1, 0, 1, 1), row(1, 0, 1, 1, 0), row(2, 0, 0, 0, 1)]
    )
    assert orig["net"] == exact["net"] == interaction["net"] == 0
    assert orig["shared_gain"] == 1 and exact["shared_gain"] == 0
    assert interaction["changed_gain"] == interaction["changed_loss"] == 1
    assert interaction["changed_net"] == 1 and interaction["shared_net"] == -1
    assert interaction["higher"] == 1 and interaction["lower"] == 2
