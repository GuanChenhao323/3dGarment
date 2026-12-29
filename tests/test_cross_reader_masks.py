from experiments.structure.cross_reader_masks import choices


def test_complementary_pairs():
    assert choices([(0, 1), (1, 2)], [1, 2], True) == {
        "mode": 0,
        "image": 0,
        "whole": 0,
        "pair": 1,
        "edge": 1,
    }
    assert choices([(0, 1), (1, 0)], [1, 2], True)["pair"] == 0
    assert choices([(0, 0), (1, 1)], [1, 2], True)["pair"] == 1


def test_joint_masks():
    keys = [(0, 1), (0, 1)]
    assert choices(keys, [3, 2], True)["image"] == 1
    assert choices(keys, [3, 1], True)["mode"] == 1
    assert not any(choices(keys, [3, 3], False).values())
    assert not any(choices(keys, [0, 3], True).values())
    assert not any(choices([], [], True).values())
