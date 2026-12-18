from collections import Counter

import numpy as np
import pytest
from factor_crossings import Factor, assemble, split


def test_new_address_preserves_marginals():
    vocab = [(), ((1, 7, 0),), ((2, 9, 0),), ((1, 8, 2),)]
    f = Factor(vocab)
    p = np.array([0.2, 0.3, 0.1, 0.4])
    q = np.exp(f.apply(np.log(p)))
    assert len(q) == 6 and q.sum() == pytest.approx(1)
    assert q[0] == pytest.approx(0.2)
    assert q[3] == pytest.approx(0.4)
    assert q[f.extended.index(((2, 7, 0),))] == pytest.approx(0.075)
    for side in [0, 1]:

        def totals(v, w, side=side):
            s = Counter()
            for k, x in zip(v[1:], w[1:], strict=True):
                s[split(k)[0], split(k)[1 + side]] += x
            return dict(s)

        assert totals(vocab, p) == pytest.approx(totals(f.extended, q))


def test_permutation_and_codes_are_joint_condition():
    a = ((0, 7, 1), (1, 4, 1), (3, 2, 0))
    b = ((0, 4, 1), (1, 7, 1), (3, 2, 0))
    assert split(a)[0] != split(b)[0]
    assert assemble(*split(a)) == a
    assert Factor([(), a, b]).extended == [(), a, b]
    with pytest.raises(ValueError):
        split(((1, 2, 0), (1, 3, 1)))
