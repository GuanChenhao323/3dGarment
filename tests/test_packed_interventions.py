import numpy as np

from experiments.structure import packed_interventions as s


def test_only_discrete_inputs_change():
    target = ({"a": 3, "b": 3}, [(("b", 2), ("a", 1), 1)])
    v = s.supply(target)
    assert set(v) == {3, 4, 5, 10}
    assert v[4].argmax(1).tolist() == [0, 2, 0, 0, 0, 1]
    assert v[10][5, 1] == v[5][5, 1] == 1
    row = [np.zeros_like(v.get(j, np.ones(4))) for j in range(11)]
    for k, ids in s.STAGES.items():
        z = s.intervene(row, v, k)
        assert [j for j, x in enumerate(z) if x is not row[j]] == sorted(ids)
        for j in (6, 7, 8, 9):
            assert z[j] is row[j]
    assert s.STAGES["flips"] == (3, 4, 10, 5)
    assert s.STAGES["roles"] == (4,) and s.STAGES["cuts"] == (3,)
