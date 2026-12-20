from experiments.structure.transfer_neighbors import decision


def test_strict_transfer_against_coupled():
    a = {
        (tag, m): {"oriented": 20, "full": 4}
        for tag in ("all", "novel")
        for m in ("coupled", "neighbor")
    }
    a["all", "neighbor"]["oriented"] += 4
    assert not decision(a)["promote"]
    a["all", "neighbor"]["oriented"] += 1
    assert decision(a)["promote"]
    a["novel", "neighbor"]["full"] -= 1
    assert not decision(a)["promote"]
