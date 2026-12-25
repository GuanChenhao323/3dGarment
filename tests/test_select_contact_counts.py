import math

import pytest
import torch

from experiments.structure import select_contact_counts as m


def test_condition_and_marginal():
    a = torch.zeros((3, m.fit.K), dtype=torch.double)
    b = a.clone()
    b[1, 2] = math.log(4.0)
    b[2, 1] = math.log(2.0)
    x = m.measures([3, 2, 1], a, b, a, a)
    y = m.measures([3, 3, 0], a, b, a, a)
    assert math.exp(x["parts"]) == pytest.approx(8.0)
    assert y["parts"] == 0
    assert x["sum"] == y["sum"] == pytest.approx(math.log(11.0))
    assert x["direct"] == x["auxiliary"] == x["rotated"] == x["prior"] == 0
    with pytest.raises(ValueError):
        m.measures([3, 2, 2], a, b, a, a)


def test_ties():
    p = {"candidate": {"actions": [5, 4, 4, 3, 9, 4, 4, 2]}}
    z = torch.zeros((3, m.fit.K))
    out = m.choose([p, p], z, z, z, z)
    assert out["counts"] == [[1, 1, 0], [1, 1, 0]]
    assert all(k == 0 for k in out["pick"].values())
