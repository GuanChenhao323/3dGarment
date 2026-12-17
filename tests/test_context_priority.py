import math

import numpy as np
from context_kernel import candidates, response
from context_priority import decide, family


def test_priority_and_lock():
    records = [((0,), [0.0], [0.0])] * 2 + [
        ((c,), [math.log(v)], [200.0]) for c, v in [(3, 1.1), (5, 1.6), (5, 2.1)]
    ]
    c = candidates([], records)
    y = response(c, records)
    single, prior, locked = decide(c, records, y, np.ones((1, 5)) / 5, [[0]])
    assert single == locked == [[0]]
    assert prior == [[["gather", 0, 1.1]]]
    assert family(c[1]) == family(c[2]) != family([["gather", 1, 1.1]])


def test_priority_preserves_complete_bundle_direction():
    records = [
        ((1, 4), [math.log(1.05), math.log(1.1)], [30.0, 200.0]),
        ((2, 3), [math.log(1.05), math.log(1.1)], [30.0, 200.0]),
    ]
    c = candidates([], records)
    single, prior, locked = decide(
        c, records, response(c, records), np.array([[-0.5, 1.5]]), [c[0]]
    )
    assert single == prior == [c[1]]
    assert locked == [c[0]]
