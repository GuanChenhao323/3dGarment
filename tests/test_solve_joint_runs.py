import pytest

pytest.importorskip("torch")
from solve_joint_runs import choose


def test_privileged_isolation():
    item = {"rank": 1, "beams": {"joint": [3, 0, 1, 2]}}
    pick = {"rank": 1, "picks": {"prior": 1}}
    free = choose(item, pick)
    assert free == {"joint": 3, "prior": 1}
    scores = {
        "rank": 1,
        "plain": {"exact": 0},
        "scores": [{"exact": int(j == 2)} for j in range(4)],
        "pool": {"joint": {"any": 1}},
    }
    assert choose(item, pick, scores) == dict(**free, oracle=2)
    scores["plain"]["exact"] = 1
    assert choose(item, pick, scores)["oracle"] == 0
    pick["picks"]["prior"] = 4
    with pytest.raises(ValueError):
        choose(item, pick)


def test_generation_failure():
    assert choose({"rank": 1, "beams": {}}, {"rank": 1, "picks": {"prior": 0}}) == {
        "prior": 0,
        "joint": 0,
    }
