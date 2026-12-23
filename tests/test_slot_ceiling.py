import pytest

from experiments.structure import slot_ceiling as g


def test_earliest_relaxation_and_unknown():
    def run(v):
        return g.obstacle({k: {"supported": n} for k, n in zip(g.ARMS, v, strict=True)})

    assert run([0, 1, 1, 1, 0]) == "four"
    assert run([0, 0, 0, 0, 0]) == "absent"
    assert run([0, -1, 1, 1, 0]) == "unresolved"
    with pytest.raises(ValueError):
        run([0, 1, 0, 1, 0])
    with pytest.raises(ValueError):
        run([0, 0, 0, 0, 1])


def test_duplicate_rotation_is_not_an_alternative():
    x, y = ("line", "b", 1, 0, 0), ("line", "", 0, 0, 0)
    vocab = [("a", (x, y)), ("a", (y, x))]
    obj = {
        "anchor": [0],
        "extra": {"four": [0], "sixteen": [0], "shift": [0]},
        "proposals": {"old": {"initial": [0], "kept": [0]}},
    }
    assert g.validate(obj, vocab)["budget"] == [0]
    obj["extra"]["sixteen"].append(1)
    with pytest.raises(ValueError):
        g.validate(obj, vocab)
