from experiments.structure.radius_rematch import paired, src


def test_only_count_missing_correspondence_on_a_discordant_pair():
    good = dict.fromkeys(src.BINARY, 1)
    missed = dict.fromkeys(src.BINARY, 0)
    lost = {**missed, "complete": 1}
    sub = [
        {"full": good, "wide": missed},
        {"full": lost, "wide": good},
        {"full": missed, "wide": missed},
    ]
    r = paired(sub, "full", "wide", {})
    assert r["signed_verified_gain"] == r["signed_verified_loss"] == 1
    assert r["signed_verified_gain_other_incomplete"] == 1
    assert r["signed_verified_loss_other_incomplete"] == 0
    assert list(r) == list(paired(sub, "wide", "full", {}))
